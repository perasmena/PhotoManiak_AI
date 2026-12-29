#include <jni.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sentencepiece_processor.h"

namespace {

inline sentencepiece::SentencePieceProcessor* AsProcessor(jlong handle) {
    if (handle == 0) {
        return nullptr;
    }
    return reinterpret_cast<sentencepiece::SentencePieceProcessor*>(static_cast<uintptr_t>(handle));
}

// Convert Java UTF-16 jstring to standard RFC 3629 UTF-8 (handles surrogate pairs / emojis properly,
// unlike JNI GetStringUTFChars which emits CESU-8 Modified UTF-8).
std::string JStringToUtf8(JNIEnv* env, jstring jstr) {
    if (jstr == nullptr) {
        return {};
    }
    const jsize len = env->GetStringLength(jstr);
    if (len <= 0) {
        return {};
    }
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (chars == nullptr) {
        return {};
    }
    std::string out;
    out.reserve(static_cast<size_t>(len) * 2);
    for (jsize i = 0; i < len; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu && (i + 1) < len) {
            const uint32_t low = chars[i + 1];
            if (low >= 0xDC00u && low <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                ++i;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    env->ReleaseStringChars(jstr, chars);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_app_inphotomaniak_ml_vector_SentencePieceNative_nativeOpen(
    JNIEnv* env,
    jobject /* thiz */,
    jstring path
) {
    if (path == nullptr) {
        return 0L;
    }
    const std::string model_path = JStringToUtf8(env, path);
    if (model_path.empty()) {
        return 0L;
    }

    try {
        auto processor = std::make_unique<sentencepiece::SentencePieceProcessor>();
        const auto status = processor->Load(model_path);
        if (!status.ok()) {
            return 0L;
        }
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(processor.release()));
    } catch (...) {
        return 0L;
    }
}

JNIEXPORT jintArray JNICALL
Java_app_inphotomaniak_ml_vector_SentencePieceNative_nativeEncode(
    JNIEnv* env,
    jobject /* thiz */,
    jlong handle,
    jstring text
) {
    auto* processor = AsProcessor(handle);
    if (processor == nullptr || text == nullptr) {
        return env->NewIntArray(0);
    }

    const std::string input = JStringToUtf8(env, text);

    std::vector<int> ids;
    try {
        const auto status = processor->Encode(input, &ids);
        if (!status.ok()) {
            return env->NewIntArray(0);
        }
    } catch (...) {
        return env->NewIntArray(0);
    }

    jintArray result = env->NewIntArray(static_cast<jsize>(ids.size()));
    if (result == nullptr) {
        return nullptr;
    }
    if (!ids.empty()) {
        std::vector<jint> jids(ids.begin(), ids.end());
        env->SetIntArrayRegion(result, 0, static_cast<jsize>(jids.size()), jids.data());
    }
    return result;
}

JNIEXPORT jint JNICALL
Java_app_inphotomaniak_ml_vector_SentencePieceNative_nativePadId(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto* processor = AsProcessor(handle);
    if (processor == nullptr) {
        return -1;
    }
    return static_cast<jint>(processor->pad_id());
}

JNIEXPORT jint JNICALL
Java_app_inphotomaniak_ml_vector_SentencePieceNative_nativeEosId(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto* processor = AsProcessor(handle);
    if (processor == nullptr) {
        return -1;
    }
    return static_cast<jint>(processor->eos_id());
}

JNIEXPORT void JNICALL
Java_app_inphotomaniak_ml_vector_SentencePieceNative_nativeClose(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto* processor = AsProcessor(handle);
    delete processor;
}

}  // extern "C"
