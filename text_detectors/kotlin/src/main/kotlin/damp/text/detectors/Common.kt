package damp.text.detectors

import java.io.File

// Общее для всех частей: хеши, беззнаковые числа, устойчивая сортировка, запись JSON.
// Перенос со страницы text_detectors/detectors-encoding-26.html: операции над 32-битными числами — как в JavaScript
// (Math.imul — умножение Int с переполнением, >>> — ushr, x >>> 0 — то же значение как беззнаковое), поэтому результат
// побитно тот же.

const val TWO32 = 4294967296.0

/** Хеш строки — как hash32 страницы (FNV-1a по кодовым точкам и перемешивание); 32 бита (беззнаковое — [unsigned]). */
fun hash32(key: String): Int {
    var v = 0x811C9DC5.toInt()
    var i = 0
    while (i < key.length) {
        val cp = key.codePointAt(i)
        v = (v xor cp) * 16777619
        i += Character.charCount(cp)
    }
    v = (v xor (v ushr 16)) * 0x7FEB352D
    v = (v xor (v ushr 15)) * 0x846CA68B.toInt()
    return v xor (v ushr 16)
}

/** Перемешивание двух чисел — как mix страницы; 32 бита. */
fun mix(a: Int, b: Int): Int {
    val h = (a * 0x9E3779B1.toInt()) xor (b * 0x85EBCA77.toInt())
    return h xor (h ushr 15)
}

/** 32 бита как беззнаковое число (x >>> 0 в JavaScript). */
fun unsigned(x: Int): Long = x.toLong() and 0xFFFFFFFFL

/** Адрес ячейки ⌊h · scale⌋ для таблицы размера c (scale = c / 2^32) — как (h * scale) | 0 в JavaScript. */
fun slot(h: Int, scale: Double): Int = (unsigned(h).toDouble() * scale).toInt()

fun interface IntComparator {
    fun compare(a: Int, b: Int): Int
}

/** Устойчивая сортировка куска [from, to) слиянием (как sort с функцией сравнения в V8). */
fun stableSort(a: IntArray, from: Int, to: Int, cmp: IntComparator) {
    val n = to - from
    if (n < 2) return
    if (n <= 24) {
        for (i in from + 1 until to) {
            val x = a[i]
            var j = i - 1
            while (j >= from && cmp.compare(a[j], x) > 0) { a[j + 1] = a[j]; j-- }
            a[j + 1] = x
        }
        return
    }
    val buf = IntArray(n)
    var src = a.copyOfRange(from, to)
    var dst = buf
    var width = 1
    // Снизу вверх: сначала куски по 24 — вставками, затем слияния.
    val run = 24
    var s = 0
    while (s < n) {
        val e = minOf(s + run, n)
        for (i in s + 1 until e) {
            val x = src[i]
            var j = i - 1
            while (j >= s && cmp.compare(src[j], x) > 0) { src[j + 1] = src[j]; j-- }
            src[j + 1] = x
        }
        s = e
    }
    width = run
    while (width < n) {
        var lo = 0
        while (lo < n) {
            val mid = minOf(lo + width, n)
            val hi = minOf(lo + 2 * width, n)
            var i = lo
            var j = mid
            var o = lo
            while (i < mid && j < hi) dst[o++] = if (cmp.compare(src[i], src[j]) <= 0) src[i++] else src[j++]
            while (i < mid) dst[o++] = src[i++]
            while (j < hi) dst[o++] = src[j++]
            lo = hi
        }
        val t = src; src = dst; dst = t
        width *= 2
    }
    src.copyInto(a, from)
}

/** Растущий массив целых (стек и списки без упаковки чисел). */
class IntList(capacity: Int = 16) {
    var data = IntArray(capacity)
    var size = 0
    fun add(x: Int) {
        if (size == data.size) data = data.copyOf(maxOf(16, data.size * 2))
        data[size++] = x
    }
    fun pop(): Int = data[--size]
    fun clear() { size = 0 }
    operator fun get(i: Int) = data[i]
    fun toIntArray(): IntArray = data.copyOf(size)
}

// ---------------------------------------------------------------- JSON
// Запись: Map → объект (порядок ключей сохраняется), List / IntArray / … → массив, числа, строки, логические, null.
// Double пишется так, что читается обратно тем же числом (целое — без «.0», как в JavaScript).
object Json {
    fun write(value: Any?, file: File) {
        file.bufferedWriter(Charsets.UTF_8).use { out -> val sb = StringBuilder(); append(sb, value); out.write(sb.toString()) }
    }

    fun string(value: Any?): String = StringBuilder().also { append(it, value) }.toString()

    fun append(sb: StringBuilder, value: Any?) {
        when (value) {
            null -> sb.append("null")
            is String -> quote(sb, value)
            is Boolean -> sb.append(value)
            is Int, is Long, is Short, is Byte -> sb.append(value)
            is Double -> number(sb, value)
            is Float -> number(sb, value.toDouble())
            is Map<*, *> -> {
                sb.append('{')
                var first = true
                for ((k, v) in value) {
                    if (!first) sb.append(',')
                    first = false
                    quote(sb, k.toString()); sb.append(':'); append(sb, v)
                }
                sb.append('}')
            }
            is IntArray -> { sb.append('['); value.forEachIndexed { i, x -> if (i > 0) sb.append(','); sb.append(x) }; sb.append(']') }
            is LongArray -> { sb.append('['); value.forEachIndexed { i, x -> if (i > 0) sb.append(','); sb.append(x) }; sb.append(']') }
            is Iterable<*> -> {
                sb.append('[')
                var first = true
                for (v in value) { if (!first) sb.append(','); first = false; append(sb, v) }
                sb.append(']')
            }
            is Array<*> -> append(sb, value.asList())
            else -> quote(sb, value.toString())
        }
    }

    private fun number(sb: StringBuilder, x: Double) {
        if (x.isNaN() || x.isInfinite()) { sb.append("null"); return }
        if (x == Math.rint(x) && Math.abs(x) < 1e15) sb.append(x.toLong()) else sb.append(x.toString())
    }

    private fun quote(sb: StringBuilder, s: String) {
        sb.append('"')
        for (ch in s) {
            when {
                ch == '"' -> sb.append("\\\"")
                ch == '\\' -> sb.append("\\\\")
                ch == '\n' -> sb.append("\\n")
                ch == '\r' -> sb.append("\\r")
                ch == '\t' -> sb.append("\\t")
                ch < ' ' || ch.isSurrogate() -> sb.append(String.format("\\u%04x", ch.code))
                else -> sb.append(ch)
            }
        }
        sb.append('"')
    }
}
