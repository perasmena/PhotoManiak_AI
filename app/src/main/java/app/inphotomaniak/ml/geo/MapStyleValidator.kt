package app.inphotomaniak.ml.geo

import app.inphotomaniak.DriveClient
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException

sealed interface StyleValidationResult {
    data class Valid(val styleUrl: String, val json: String) : StyleValidationResult
    data class Invalid(val reason: String) : StyleValidationResult
}

class MapStyleValidator(
    private val mapLibreHttp: OkHttpClient,
    private val isMapTilesEnabled: () -> Boolean,
    private val maxResponseBytes: Long = DEFAULT_MAX_RESPONSE_BYTES,
) {

    suspend fun validate(styleUrl: String): StyleValidationResult = withContext(Dispatchers.IO) {
        if (!isMapTilesEnabled()) {
            return@withContext StyleValidationResult.Invalid("Map tiles are disabled by user")
        }
        validateExactUrl(styleUrl, "style URL")?.let { reason ->
            return@withContext StyleValidationResult.Invalid(reason)
        }
        val styleJson = try {
            fetchCappedString(styleUrl)
        } catch (e: IOException) {
            return@withContext StyleValidationResult.Invalid(e.message ?: "Failed to fetch map style")
        }
        validateStyleJson(styleUrl, styleJson) { tileJsonUrl ->
            fetchCappedString(tileJsonUrl)
        }
    }

    fun validateStyleJson(
        styleUrl: String,
        styleJson: String,
        fetchTileJson: (String) -> String,
    ): StyleValidationResult {
        if (!isMapTilesEnabled()) {
            return StyleValidationResult.Invalid("Map tiles are disabled by user")
        }
        validateExactUrl(styleUrl, "style URL")?.let { reason ->
            return StyleValidationResult.Invalid(reason)
        }
        val root = try {
            JSONObject(styleJson)
        } catch (e: JSONException) {
            return StyleValidationResult.Invalid("Invalid style JSON: ${e.message}")
        }

        // Validate sprite (both legacy String and MapLibre v13 Array of {id, url}).
        if (root.has("sprite") && !root.isNull("sprite")) {
            when (val sprite = root.opt("sprite")) {
                is String -> validateTemplateUrl(sprite, "sprite")?.let {
                    return StyleValidationResult.Invalid(it)
                }
                is JSONArray -> {
                    for (i in 0 until sprite.length()) {
                        val item = sprite.optJSONObject(i)
                            ?: return StyleValidationResult.Invalid("Invalid sprite entry at index $i")
                        val url = item.optString("url", "")
                        validateTemplateUrl(url, "sprite[$i].url")?.let {
                            return StyleValidationResult.Invalid(it)
                        }
                    }
                }
                else -> return StyleValidationResult.Invalid("Unsupported sprite format")
            }
        }

        // Validate glyphs URL template.
        if (root.has("glyphs") && !root.isNull("glyphs")) {
            val glyphs = root.opt("glyphs") as? String
                ?: return StyleValidationResult.Invalid("glyphs must be a URL string")
            validateTemplateUrl(glyphs, "glyphs")?.let {
                return StyleValidationResult.Invalid(it)
            }
        }

        // Validate sources (tiles arrays and depth-1 recursive TileJSON at url).
        if (root.has("sources") && !root.isNull("sources")) {
            val sources = root.optJSONObject("sources")
                ?: return StyleValidationResult.Invalid("sources must be a JSON object")
            val keys = sources.keys()
            while (keys.hasNext()) {
                val sourceName = keys.next()
                val source = sources.optJSONObject(sourceName)
                    ?: return StyleValidationResult.Invalid("Source '$sourceName' must be a JSON object")

                if (source.has("tiles") && !source.isNull("tiles")) {
                    val tiles = source.optJSONArray("tiles")
                        ?: return StyleValidationResult.Invalid("Source '$sourceName'.tiles must be an array")
                    validateTilesArray(tiles, "sources.$sourceName.tiles")?.let {
                        return StyleValidationResult.Invalid(it)
                    }
                }

                if (source.has("url") && !source.isNull("url")) {
                    val tileJsonUrl = source.opt("url") as? String
                        ?: return StyleValidationResult.Invalid("Source '$sourceName'.url must be a string")
                    validateExactUrl(tileJsonUrl, "sources.$sourceName.url")?.let {
                        return StyleValidationResult.Invalid(it)
                    }

                    val tileJsonText = try {
                        fetchTileJson(tileJsonUrl)
                    } catch (e: IOException) {
                        return StyleValidationResult.Invalid(
                            "Failed to fetch TileJSON for '$sourceName': ${e.message}",
                        )
                    }
                    if (tileJsonText.toByteArray(Charsets.UTF_8).size.toLong() > maxResponseBytes) {
                        return StyleValidationResult.Invalid(
                            "TileJSON for '$sourceName' exceeds $maxResponseBytes bytes",
                        )
                    }
                    val tileJson = try {
                        JSONObject(tileJsonText)
                    } catch (e: JSONException) {
                        return StyleValidationResult.Invalid(
                            "Invalid TileJSON for '$sourceName': ${e.message}",
                        )
                    }
                    // Strictly depth 1: validate tiles array only, never recurse into nested url.
                    if (tileJson.has("tiles") && !tileJson.isNull("tiles")) {
                        val tiles = tileJson.optJSONArray("tiles")
                            ?: return StyleValidationResult.Invalid("TileJSON '$sourceName'.tiles must be an array")
                        validateTilesArray(tiles, "tilejson.$sourceName.tiles")?.let {
                            return StyleValidationResult.Invalid(it)
                        }
                    }
                }
            }
        }

        return StyleValidationResult.Valid(styleUrl = styleUrl, json = styleJson)
    }

    private fun validateTilesArray(tiles: JSONArray, fieldLabel: String): String? {
        for (i in 0 until tiles.length()) {
            val tileUrl = tiles.opt(i) as? String
                ?: return "$fieldLabel[$i] must be a URL string"
            validateTemplateUrl(tileUrl, "$fieldLabel[$i]")?.let { return it }
        }
        return null
    }

    private fun validateExactUrl(rawUrl: String, fieldLabel: String): String? {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) return "Empty $fieldLabel"
        val parsed = trimmed.toHttpUrlOrNull() ?: return "Invalid $fieldLabel: $rawUrl"
        return try {
            DriveClient.validateMapTileUrl(parsed, isMapTilesEnabled)
            null
        } catch (e: IOException) {
            "Rejected $fieldLabel: ${e.message}"
        }
    }

    private fun validateTemplateUrl(rawUrl: String, fieldLabel: String): String? {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) return "Empty $fieldLabel"
        if (!trimmed.startsWith("https://", ignoreCase = true)) {
            return "Rejected $fieldLabel: only HTTPS URLs are allowed"
        }
        val afterScheme = trimmed.substring(8)
        val authority = afterScheme.substringBefore('/').substringBefore('?').substringBefore('#')
        val rawHost = authority.substringBefore(':').substringAfterLast('@').trimEnd('.')
        if (DriveClient.isBlockedOsmHost(rawHost)) {
            return "Rejected $fieldLabel: blocked OSM tile host $rawHost"
        }
        val sanitized = TEMPLATE_TOKEN_REGEX.replace(trimmed, "a")
        val parsed = sanitized.toHttpUrlOrNull() ?: return "Invalid $fieldLabel: $rawUrl"
        return try {
            DriveClient.validateMapTileUrl(parsed, isMapTilesEnabled)
            null
        } catch (e: IOException) {
            "Rejected $fieldLabel: ${e.message}"
        }
    }

    private fun fetchCappedString(url: String): String {
        val request = Request.Builder().url(url).get().build()
        mapLibreHttp.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IOException("HTTP ${response.code} fetching $url")
            }
            val body = response.body ?: throw IOException("Empty response body from $url")
            val contentLength = body.contentLength()
            if (contentLength > maxResponseBytes) {
                throw IOException("Response exceeds $maxResponseBytes bytes")
            }
            val out = ByteArrayOutputStream()
            val buf = ByteArray(8 * 1024)
            var total = 0L
            body.byteStream().use { input ->
                while (true) {
                    val read = input.read(buf)
                    if (read == -1) break
                    total += read
                    if (total > maxResponseBytes) {
                        throw IOException("Response exceeds $maxResponseBytes bytes")
                    }
                    out.write(buf, 0, read)
                }
            }
            return out.toString(Charsets.UTF_8.name())
        }
    }

    companion object {
        const val DEFAULT_MAX_RESPONSE_BYTES: Long = 256L * 1024
        private val TEMPLATE_TOKEN_REGEX = Regex("\\{[^}]+\\}")
    }
}
