package damp.text.detectors

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption
import java.util.Locale

// Текст для потокового обучения: номера символов читаются кусками, весь текст в памяти не нужен.
//   SymbolSource — откуда читать (массив в памяти или файл номеров);
//   IdsFile — файл номеров: <имя>.ids — номера по 2 байта (little-endian), <имя>.json — символы (номер — по первому
//   появлению), число символов и сколько раз встречен каждый символ;
//   encodeText — текст (UTF-8) → файл номеров, потоком; с normalise — как normalise() (строчные буквы, пробельные знаки
//   подряд — один пробел): строчные буквы считаются по словам (между пробельными знаками), а правила строчных букв
//   (конечная сигма) не переходят через пробельный знак — результат тот же, что у всего текста сразу.

interface SymbolSource {
    val n: Long
    /** Номера символов [from, from + len) → dst[off …]. Можно звать из нескольких потоков сразу. */
    fun read(from: Long, dst: IntArray, off: Int, len: Int)
}

class ArraySource(private val text: IntArray) : SymbolSource {
    override val n: Long get() = text.size.toLong()
    override fun read(from: Long, dst: IntArray, off: Int, len: Int) { text.copyInto(dst, off, from.toInt(), from.toInt() + len) }
}

/** Первые n номеров другого источника (кусок большого файла номеров). */
class PrefixSource(private val source: SymbolSource, override val n: Long) : SymbolSource {
    override fun read(from: Long, dst: IntArray, off: Int, len: Int) {
        require(from + len <= n) { "чтение за концом куска" }
        source.read(from, dst, off, len)
    }
}

/** Сколько раз встречен каждый символ в первых n номерах (alphabet — число символов). */
fun countSymbols(source: SymbolSource, alphabet: Int): LongArray {
    val counts = LongArray(alphabet)
    val buf = IntArray(1 shl 16)
    var pos = 0L
    while (pos < source.n) {
        val len = minOf(buf.size.toLong(), source.n - pos).toInt()
        source.read(pos, buf, 0, len)
        for (i in 0 until len) counts[buf[i]]++
        pos += len
    }
    return counts
}

/** Последовательное чтение с места pos (буфер на block номеров). */
class Cursor(private val source: SymbolSource, private var pos: Long, private val block: Int = 1 shl 15) {
    private val buf = IntArray(block)
    private var at = 0
    private var filled = 0

    fun next(): Int {
        if (at == filled) {
            val len = minOf(block.toLong(), source.n - pos).toInt()
            if (len <= 0) throw IndexOutOfBoundsException("чтение за концом текста: $pos")
            source.read(pos, buf, 0, len)
            pos += len; at = 0; filled = len
        }
        return buf[at++]
    }
}

class IdsFile(base: File) : SymbolSource, AutoCloseable {
    val symbols: List<String>
    val counts: LongArray
    override val n: Long
    private val channel: FileChannel = FileChannel.open(File(base.path + ".ids").toPath(), StandardOpenOption.READ)
    private val local = ThreadLocal.withInitial { ByteBuffer.allocate(1 shl 17).order(ByteOrder.LITTLE_ENDIAN) }

    init {
        @Suppress("UNCHECKED_CAST")
        val meta = parseMeta(File(base.path + ".json").readText(Charsets.UTF_8))
        symbols = meta.first; counts = meta.second; n = meta.third
        if (channel.size() != n * 2) throw IllegalStateException("${base.path}.ids: ${channel.size()} байт, ждали ${n * 2}")
    }

    override fun read(from: Long, dst: IntArray, off: Int, len: Int) {
        var done = 0
        var bb = local.get()
        while (done < len) {
            val part = minOf(len - done, bb.capacity() / 2)
            bb.clear(); bb.limit(part * 2)
            var pos = (from + done) * 2
            while (bb.hasRemaining()) { val r = channel.read(bb, pos); if (r < 0) throw IllegalStateException("конец файла"); pos += r }
            bb.flip()
            for (j in 0 until part) dst[off + done + j] = bb.getShort().toInt() and 0xFFFF
            done += part
        }
    }

    override fun close() = channel.close()

    companion object {
        /** Разбор <имя>.json (его пишет encodeText): символы, счёт символов, длина. */
        fun parseMeta(json: String): Triple<List<String>, LongArray, Long> {
            val n = Regex("\"n\":(\\d+)").find(json)!!.groupValues[1].toLong()
            val countsText = Regex("\"counts\":\\[([^\\]]*)]").find(json)!!.groupValues[1]
            val counts = if (countsText.isBlank()) LongArray(0) else countsText.split(',').map { it.trim().toLong() }.toLongArray()
            val symStart = json.indexOf("\"symbols\":[") + "\"symbols\":[".length
            val symbols = ArrayList<String>()
            var i = symStart
            while (json[i] != ']') {
                if (json[i] == ',') { i++; continue }
                require(json[i] == '"')
                val sb = StringBuilder()
                i++
                while (json[i] != '"') {
                    if (json[i] == '\\') {
                        i++
                        when (json[i]) {
                            'n' -> sb.append('\n'); 'r' -> sb.append('\r'); 't' -> sb.append('\t')
                            'u' -> { sb.append(json.substring(i + 1, i + 5).toInt(16).toChar()); i += 4 }
                            else -> sb.append(json[i])
                        }
                    } else sb.append(json[i])
                    i++
                }
                symbols.add(sb.toString())
                i++
            }
            require(symbols.size == counts.size) { "символов ${symbols.size}, счётов ${counts.size}" }
            return Triple(symbols, counts, n)
        }
    }
}

/**
 * Текст (UTF-8) из input → файл номеров base.ids + base.json. normaliseIt — как normalise(). Номер символа — по первому
 * появлению; символов больше 65 535 — ошибка (номер — 2 байта).
 */
fun encodeText(input: InputStream, normaliseIt: Boolean, base: File): Triple<List<String>, LongArray, Long> {
    val symbols = ArrayList<String>()
    val index = HashMap<Int, Int>()
    var counts = LongArray(256)
    var n = 0L
    val out = BufferedOutputStream(FileOutputStream(File(base.path + ".ids")), 1 shl 20)
    fun emit(cp: Int) {
        val id = index.getOrPut(cp) {
            if (symbols.size >= 65535) throw IllegalStateException("символов больше 65 535 — номер не помещается в 2 байта")
            symbols.add(String(Character.toChars(cp))); symbols.size - 1
        }
        if (id >= counts.size) counts = counts.copyOf(counts.size * 2)
        counts[id]++
        out.write(id and 0xFF); out.write(id ushr 8)
        n++
    }
    fun emitString(s: String) { var i = 0; while (i < s.length) { val cp = s.codePointAt(i); i += Character.charCount(cp); emit(cp) } }
    val reader = InputStreamReader(input, Charsets.UTF_8)
    val buf = CharArray(1 shl 16)
    val word = StringBuilder()
    var space = false
    var high: Char? = null  // половина суррогатной пары на границе чтения
    while (true) {
        val r = reader.read(buf)
        if (r < 0) break
        var i = 0
        while (i < r) {
            var ch = buf[i++]
            val cp: Int
            if (high != null) {
                val h = high; high = null
                if (Character.isLowSurrogate(ch)) cp = Character.toCodePoint(h, ch)
                else { // одинокая половина — свой символ, как в JavaScript
                    if (!normaliseIt) emit(h.code) else word.append(h)
                    i--; continue
                }
            } else if (Character.isHighSurrogate(ch)) {
                if (i < r) {
                    val lo = buf[i]
                    if (Character.isLowSurrogate(lo)) { i++; cp = Character.toCodePoint(ch, lo) } else cp = ch.code
                } else { high = ch; continue }
            } else cp = ch.code
            if (!normaliseIt) { emit(cp); continue }
            if (isJsSpace(cp)) {
                if (word.isNotEmpty()) { emitString(word.toString().lowercase(Locale.ROOT)); word.setLength(0) }
                if (!space) emit(' '.code)
                space = true
            } else {
                word.appendCodePoint(cp); space = false
            }
        }
    }
    high?.let { if (!normaliseIt) emit(it.code) else word.append(it) }
    if (word.isNotEmpty()) emitString(word.toString().lowercase(Locale.ROOT))
    out.close()
    counts = counts.copyOf(symbols.size)
    File(base.path + ".json").writeText(Json.string(linkedMapOf("n" to n, "symbols" to symbols, "counts" to counts)), Charsets.UTF_8)
    return Triple(symbols, counts, n)
}
