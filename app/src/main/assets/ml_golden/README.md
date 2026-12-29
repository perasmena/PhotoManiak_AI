# Golden Self-Test Assets (`ml_golden/`)

Real reference assets verified on **Pixel 10 Pro (`arm64-v8a`, Android 17 / SDK 37, ORT Android `1.32.0`, SentencePiece `v0.2.1` JNI)**.

## Pinned Upstream Model Revisions
- **OpenCV Zoo** (`opencv/opencv_zoo`): commit `48b10fa505aeb51fbd127fc60a5c660040e823b7`
  - `face_detection_yunet_2023mar.onnx` (MIT, `232,589` B, input `[1,3,640,640]` BGR)
  - `face_recognition_sface_2021dec_int8.onnx` (Apache-2.0, `9,896,933` B, input `[1,3,112,112]` RGB)
- **SigLIP 2** (`onnx-community/siglip2-base-patch16-224-ONNX`): commit `dedd1e35000301332db9d8d769b3c0f9d5af72ad`
  - `onnx/vision_model_q4.onnx` (Apache-2.0, `63,267,466` B, FP32 `Conv` + `MatMulNBits`, output `pooler_output`)
  - `onnx/text_model_int8.onnx` (Apache-2.0, `283,438,275` B, output `pooler_output`)
  - `tokenizer.model` (Apache-2.0, `4,241,003` B, `eos_id=1`, `pad_id=0`)
- **GeoNames `cities5000`** (CC BY 4.0): 70,295 rows (`6,512,640` B uncompressed, `2,981,868` B `.gz`)

## Golden Images (Apache-2.0 OpenCV `samples/data/`)
- `face_sample_320.png`: 320×320 crop from `messi5.jpg` (YuNet `640×640` score `0.9283`).
- `siglip_sample_224.png`: 224×224 resize from `fruits.jpg`.

## Verified Pixel 10 Pro Parity & Benchmark (`runRealModels=true`)
- `sface_ref.bin` (128-d float32 LE): cosine **`0.9935`** (`>= 0.99`)
- `vision_ref.bin` (768-d float32 LE, `vision_model_q4.onnx`): cosine **`1.0000`** (`>= 0.99`)
- `text_int8_ref.bin` (768-d float32 LE, `"dog in snow"`): cosine **`0.9996`** (`>= 0.99`)
- `text_q4_ref.bin`: placeholder (not pulled before test-app uninstall; `DEFAULT_USE_Q4_TEXT = false`)
- `Task1QuantizationBenchmark` (50 EN/FR/DE/IT/ES queries × 200 vectors):
  - **INT8:** `Recall@20 = 0.9850`, `2,730 ms` (`54.6 ms/q`), PSS `289.1 -> 274.0 MB`
  - **Q4 (4-bit `GatherBlockQuantized`):** `Recall@20 = 0.8770` (`delta = 0.1080`), `3,178 ms` (`63.6 ms/q`), PSS `273.8 -> 274.0 MB`
- **GeoNames offline:** Savusavu `76.08 km` (`2.87 ms`), Tromsø/Tromsdalen `57.36 km` (`2.31 ms`).
