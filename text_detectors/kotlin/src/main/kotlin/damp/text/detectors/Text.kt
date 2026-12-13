package damp.text.detectors

import java.util.Locale

// Текст и окна позиции — расчётная часть главного потока страницы (разделы «хеш и символы», «текст», «слои детекторов»).
// Не перенесено: биты символов для полос «Биты» / «Гаусс», отрисовка, разбор поля ввода (места UTF-16), загрузка книги.

/** Пробельный знак — как \s в JavaScript. */
fun isJsSpace(cp: Int): Boolean = when (cp) {
    0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF -> true
    else -> cp in 0x2000..0x200A
}

/** Текст из файла, как на странице: буквы строчные, пробельные знаки подряд — один пробел. */
fun normalise(raw: String): String {
    val low = raw.lowercase(Locale.ROOT)
    val sb = StringBuilder(low.length)
    var space = false
    var i = 0
    while (i < low.length) {
        val cp = low.codePointAt(i)
        i += Character.charCount(cp)
        if (isJsSpace(cp)) {
            if (!space) sb.append(' ')
            space = true
        } else {
            sb.appendCodePoint(cp)
            space = false
        }
    }
    return sb.toString()
}

/** Символы строки по кодовым точкам (как Array.from). */
fun codePoints(value: String): List<String> {
    val out = ArrayList<String>(value.length)
    var i = 0
    while (i < value.length) {
        val cp = value.codePointAt(i)
        val len = Character.charCount(cp)
        out.add(value.substring(i, i + len))
        i += len
    }
    return out
}

/**
 * Текст: номера символов (номер — по первому появлению), места каждого символа (occ — по символам подряд, occStart).
 */
class Text(chars: List<String>) {
    val symbols = ArrayList<String>()
    private val index = HashMap<String, Int>()
    val text: IntArray
    val n: Int = chars.size
    val occStart: IntArray
    val occ: IntArray

    constructor(value: String) : this(codePoints(value))

    init {
        text = IntArray(n)
        for (i in 0 until n) {
            val c = chars[i]
            text[i] = index.getOrPut(c) { symbols.add(c); symbols.size - 1 }
        }
        val a = symbols.size
        occStart = IntArray(a + 1)
        for (i in 0 until n) occStart[text[i] + 1]++
        for (c in 0 until a) occStart[c + 1] += occStart[c]
        occ = IntArray(n)
        val fill = occStart.copyOf(a)
        for (i in 0 until n) occ[fill[text[i]]++] = i
    }

    val alphabet: Int get() = symbols.size

    fun lowerBound(c: Int, x: Int): Int {
        var lo = occStart[c]
        var hi = occStart[c + 1]
        while (lo < hi) { val m = (lo + hi) ushr 1; if (occ[m] < x) lo = m + 1 else hi = m }
        return lo
    }

    fun countIn(c: Int, a: Int, b: Int): Int = if (a < b) lowerBound(c, b) - lowerBound(c, a) else 0

    fun hasIn(c: Int, a: Int, b: Int): Boolean {
        if (a >= b) return false
        val k = lowerBound(c, a)
        return k < occStart[c + 1] && occ[k] < b
    }

    /** Набор букв куска [s, e) по возрастанию номера: короткий (до SCAN) — перебором, длинный — по местам символов. */
    fun letterSet(s: Int, e: Int): IntArray {
        if (e - s <= SCAN) {
            val seen = BooleanArray(symbols.size)
            val out = IntList()
            for (k in s until e) { val c = text[k]; if (!seen[c]) { seen[c] = true; out.add(c) } }
            val r = out.toIntArray()
            r.sort()
            return r
        }
        val out = IntList()
        for (c in 0 until symbols.size) if (hasIn(c, s, e)) out.add(c)
        return out.toIntArray()
    }

    companion object {
        const val SCAN = 512
    }
}

/** Ширины «Авто»: 1, 3, 5, 9, 17, …, пока ширина меньше длины текста. */
fun automaticWidths(length: Int): IntArray {
    val sizes = IntList()
    sizes.add(1)
    var span = 2L
    while (sizes[sizes.size - 1] < length) { sizes.add((span + 1).toInt()); span *= 2 }
    return sizes.toIntArray()
}

/** Ширины вручную: нечётные целые ≥ 1 через пробел, запятую или точку с запятой; null — запись неверна. */
fun parseWidths(value: String): IntArray? {
    val tokens = value.trim().split(Regex("[\\s,;]+")).filter { it.isNotEmpty() }
    if (tokens.isEmpty() || tokens.any { !it.matches(Regex("^\\d+$")) }) return null
    val sizes = tokens.map { it.toBigInteger() }
    if (sizes.any { it > Int.MAX_VALUE.toBigInteger() || it < java.math.BigInteger.ONE || it.testBit(0).not() }) return null
    return sizes.map { it.toInt() }.distinct().sorted().toIntArray()
}

/** Окна слоёв: L — [−w, 0], C — [−(w − 1)/2, (w − 1)/2], R — [0, w]; по сторонам L, C, R, в стороне — слои снизу вверх. */
fun rangesOf(widths: IntArray): Array<IntArray> {
    val out = ArrayList<IntArray>()
    for (side in 0..2) for (w in widths) {
        out.add(
            when (side) {
                0 -> intArrayOf(-w, 0)
                2 -> intArrayOf(0, w)
                else -> intArrayOf(-(w - 1) / 2, (w - 1) / 2)
            }
        )
    }
    return out.toTypedArray()
}

/** Окно позиции: место [start, end), живое ли (совпавшее с нижним у края текста — не детектор), набор букв. */
class Window(val side: Int, val level: Int, val start: Int, val end: Int, val live: Boolean, val letters: IntArray?)

/** Окна позиции i: по сторонам, слои снизу вверх (как windowsAt страницы). */
fun windowsAt(t: Text, widths: IntArray, ranges: Array<IntArray>, i: Int): List<Window> {
    val out = ArrayList<Window>()
    for (side in 0..2) {
        var ps = -1
        var pe = -1
        for (level in widths.indices) {
            val r = ranges[side * widths.size + level]
            val start = maxOf(0, i + r[0])
            val end = minOf(t.n, i + r[1] + 1)
            if (start == ps && end == pe) { out.add(Window(side, level, start, end, false, null)); continue }
            ps = start; pe = end
            out.add(Window(side, level, start, end, true, t.letterSet(start, end)))
        }
    }
    return out
}
