package com.shadowzero.remote

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/* The picture on a model card: an STL or OBJ mesh drawn by a small software renderer (no GPU, so it runs anywhere the card is), seen the
 * way the PC page's card sees it (isometric, 35 degrees round and 30 up), shaded with the page's lights, its feature edges drawn, on the
 * page's dark background.  Plain Kotlin on an ARGB pixel array, so the JVM tests run it. */

/** The triangles of a mesh file, nine floats each: a binary or ASCII STL, or an OBJ. */
fun parseMesh(name: String, bytes: ByteArray): FloatArray {
    val tris = if (name.substringAfterLast('.').equals("obj", true)) parseObj(String(bytes, Charsets.UTF_8)) else parseStl(bytes)
    require(tris.isNotEmpty()) { "no triangles found" }
    require(tris.all { it.isFinite() }) { "the file holds coordinates that are not numbers" }
    return tris
}

fun parseStl(b: ByteArray): FloatArray {
    if (b.size >= 84) {
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        val n = bb.getInt(80).toLong() and 0xffffffffL
        if (84 + 50 * n == b.size.toLong()) {
            val out = FloatArray((n * 9).toInt())
            for (i in 0 until n.toInt()) for (k in 0 until 9) out[i * 9 + k] = bb.getFloat(84 + i * 50 + 12 + k * 4)
            return out
        }
    }
    val v = FloatList()
    for (m in Regex("""vertex\s+(\S+)\s+(\S+)\s+(\S+)""").findAll(String(b, Charsets.ISO_8859_1))) {
        for (g in 1..3) v.add(m.groupValues[g].toFloatOrNull() ?: Float.NaN)
    }
    return v.toArray().let { it.copyOf(it.size / 9 * 9) }
}

fun parseObj(s: String): FloatArray {
    val p = FloatList()
    val out = FloatList()
    for (line in s.lineSequence()) {
        val f = line.trim().split(Regex("""\s+"""))
        when (f[0]) {
            "v" -> if (f.size >= 4) for (k in 1..3) p.add(f[k].toFloatOrNull() ?: Float.NaN)
            "f" -> {
                val nv = p.size / 3
                val ix = f.drop(1).mapNotNull { it.substringBefore('/').toIntOrNull() }.map { if (it < 0) nv + it else it - 1 }
                for (k in 1 until ix.size - 1) for (j in intArrayOf(ix[0], ix[k], ix[k + 1])) {
                    if (j in 0 until nv) for (c in 0..2) out.add(p[j * 3 + c]) else repeat(3) { out.add(0f) }
                }
            }
        }
    }
    return out.toArray()
}

/** A growable float array (a list of boxed floats would take four times the memory for a large mesh). */
class FloatList {
    private var a = FloatArray(1024)
    var size = 0; private set
    fun add(x: Float) { if (size == a.size) a = a.copyOf(a.size * 2); a[size++] = x }
    operator fun get(i: Int) = a[i]
    fun toArray() = a.copyOf(size)
}

private fun lin(c: Int) = (c / 255.0).pow(2.2)
private fun mix(a: Int, b: Int, t: Double): Int {
    val tt = t.coerceIn(0.0, 1.0)
    fun ch(s: Int) = (((a shr s) and 255) * (1 - tt) + ((b shr s) and 255) * tt).roundToInt()
    return (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
}

/** The card's background at (x, y): the page's radial gradient, lighter where the model sits. */
fun cardBackground(x: Int, y: Int, w: Int, h: Int): Int {
    val d = sqrt((x + 0.5 - w / 2.0).pow(2) + (y + 0.5 - h * 0.42).pow(2)) / (max(w, h) * 0.75)
    return mix(0x2a3145, 0x0d1018, d)
}

/** The mesh drawn into a [w] x [h] picture (ARGB), [ss] x [ss] samples a pixel; feature edges drawn for meshes up to [edgesUpTo] triangles. */
fun renderMesh(tris: FloatArray, w: Int, h: Int, ss: Int = 2, color: Int = 0xaab4c8, edgesUpTo: Int = 400_000): IntArray {
    val n = tris.size / 9
    val W = w * ss
    val H = h * ss
    val ca = cos(Math.toRadians(35.0)); val sa = sin(Math.toRadians(35.0))
    val ce = cos(Math.toRadians(30.0)); val se = sin(Math.toRadians(30.0))
    var lo = doubleArrayOf(Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE)
    var hi = doubleArrayOf(-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE)
    for (i in 0 until n * 3) for (c in 0..2) { val v = tris[i * 3 + c].toDouble(); if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v }
    val mid = DoubleArray(3) { (lo[it] + hi[it]) / 2 }
    val radius = max(1e-9, sqrt((0..2).sumOf { (hi[it] - lo[it]).pow(2) }) / 2)
    // screen x, screen y (up), depth (away from the viewer) of a point, as the page's project(p, 35, 30)
    val q = DoubleArray(3)
    fun project(i: Int) {
        val x = tris[i * 3] - mid[0]; val y = tris[i * 3 + 1] - mid[1]; val z = tris[i * 3 + 2] - mid[2]
        val x1 = x * ca + y * sa; val y1 = -x * sa + y * ca
        q[0] = x1; q[1] = y1 * se + z * ce; q[2] = y1 * ce - z * se
    }
    var x0 = Double.MAX_VALUE; var x1 = -Double.MAX_VALUE; var y0 = Double.MAX_VALUE; var y1 = -Double.MAX_VALUE
    for (i in 0 until n * 3) { project(i); x0 = min(x0, q[0]); x1 = max(x1, q[0]); y0 = min(y0, q[1]); y1 = max(y1, q[1]) }
    val scale = 0.86 * min(W / max(x1 - x0, 1e-9), H / max(y1 - y0, 1e-9))
    val cx = W / 2.0 - scale * (x0 + x1) / 2
    val cy = H / 2.0 + scale * (y0 + y1) / 2
    val zbuf = FloatArray(W * H) { Float.POSITIVE_INFINITY }
    val cbuf = IntArray(W * H) { -1 }
    val base = doubleArrayOf(lin((color shr 16) and 255), lin((color shr 8) and 255), lin(color and 255))
    // the page's lights (ui.rs V3D_FS), in view space: x right, y up, z toward the viewer
    fun unit(x: Double, y: Double, z: Double): DoubleArray { val l = sqrt(x * x + y * y + z * z); return doubleArrayOf(x / l, y / l, z / l) }
    val l1 = unit(-0.45, 0.62, 0.64); val l2 = unit(0.78, 0.12, 0.42); val l3 = unit(0.15, -0.55, 0.35)
    val h1 = unit(l1[0], l1[1], l1[2] + 1); val h2 = unit(l2[0], l2[1], l2[2] + 1)
    fun shade(nx: Double, ny: Double, nz: Double): Int {
        val d1 = max(0.0, nx * l1[0] + ny * l1[1] + nz * l1[2]); val d2 = max(0.0, nx * l2[0] + ny * l2[1] + nz * l2[2]); val d3 = max(0.0, nx * l3[0] + ny * l3[1] + nz * l3[2])
        val up = 0.5 + 0.5 * ny
        val amb = doubleArrayOf(0.10 + 0.26 * up, 0.09 + 0.31 * up, 0.09 + 0.37 * up)
        val k1 = doubleArrayOf(0.82, 0.79, 0.74); val k2 = doubleArrayOf(0.20, 0.24, 0.32)
        val spec = max(0.0, nx * h1[0] + ny * h1[1] + nz * h1[2]).pow(56.0) * 0.30 + max(0.0, nx * h2[0] + ny * h2[1] + nz * h2[2]).pow(18.0) * 0.06
        val rim = (1 - max(0.0, nz)).pow(3.0)
        val rimC = doubleArrayOf(0.07, 0.09, 0.13)
        var out = 0
        for (c in 0..2) {
            var v = base[c] * (amb[c] + d1 * k1[c] + d2 * k2[c] + d3 * 0.10) + spec + rim * rimC[c]
            v = v / (1 + 0.16 * v) * 1.08
            out = (out shl 8) or (v.coerceIn(0.0, 1.0).pow(1 / 2.2) * 255).roundToInt()
        }
        return out
    }
    val sx = DoubleArray(3); val sy = DoubleArray(3); val sd = DoubleArray(3); val p3 = Array(3) { DoubleArray(3) }
    for (f in 0 until n) {
        for (k in 0..2) { project(f * 3 + k); p3[k][0] = q[0]; p3[k][1] = q[1]; p3[k][2] = q[2]; sx[k] = cx + scale * q[0]; sy[k] = cy - scale * q[1]; sd[k] = q[2] }
        val ux = p3[1][0] - p3[0][0]; val uy = p3[1][1] - p3[0][1]; val ud = p3[1][2] - p3[0][2]
        val vx = p3[2][0] - p3[0][0]; val vy = p3[2][1] - p3[0][1]; val vd = p3[2][2] - p3[0][2]
        var nx = uy * vd - ud * vy; var ny = ud * vx - ux * vd; var nd = ux * vy - uy * vx
        val nl = sqrt(nx * nx + ny * ny + nd * nd)
        if (nl < 1e-30) continue
        nx /= nl; ny /= nl; nd /= nl
        if (nd > 0) { nx = -nx; ny = -ny; nd = -nd }   // either side is drawn, lit from the side that faces the viewer
        val col = shade(nx, ny, -nd)
        val area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0])
        if (abs(area) < 1e-12) continue
        val bx0 = max(0, floor(min(sx[0], min(sx[1], sx[2]))).toInt()); val bx1 = min(W - 1, ceil(max(sx[0], max(sx[1], sx[2]))).toInt())
        val by0 = max(0, floor(min(sy[0], min(sy[1], sy[2]))).toInt()); val by1 = min(H - 1, ceil(max(sy[0], max(sy[1], sy[2]))).toInt())
        val inv = 1 / area
        for (py in by0..by1) {
            val yy = py + 0.5
            for (px in bx0..bx1) {
                val xx = px + 0.5
                val w0 = ((sx[2] - sx[1]) * (yy - sy[1]) - (sy[2] - sy[1]) * (xx - sx[1])) * inv
                val w1 = ((sx[0] - sx[2]) * (yy - sy[2]) - (sy[0] - sy[2]) * (xx - sx[2])) * inv
                val w2 = 1 - w0 - w1
                if (w0 < 0 || w1 < 0 || w2 < 0) continue
                val d = (w0 * sd[0] + w1 * sd[1] + w2 * sd[2]).toFloat()
                val at = py * W + px
                if (d < zbuf[at]) { zbuf[at] = d; cbuf[at] = col }
            }
        }
    }
    if (n <= edgesUpTo) drawEdges(tris, n, radius, ss, W, H, zbuf, cbuf, color, ::project, q, cx, cy, scale)
    // ss x ss samples to a pixel; samples the model does not cover take the background
    val out = IntArray(w * h)
    for (y in 0 until h) for (x in 0 until w) {
        val bg = cardBackground(x, y, w, h)
        var r = 0; var g = 0; var b = 0
        for (j in 0 until ss) for (i in 0 until ss) {
            val c = cbuf[(y * ss + j) * W + x * ss + i].let { if (it < 0) bg else it }
            r += (c shr 16) and 255; g += (c shr 8) and 255; b += c and 255
        }
        val k = ss * ss
        out[y * w + x] = (0xff shl 24) or ((r / k) shl 16) or ((g / k) shl 8) or (b / k)
    }
    return out
}

/** The edges where faces meet at over 28 degrees, and open edges, drawn dark over the shading where they are not hidden (ui.rs prepModel). */
private fun drawEdges(
    tris: FloatArray, n: Int, radius: Double, ss: Int, W: Int, H: Int, zbuf: FloatArray, cbuf: IntArray, color: Int,
    project: (Int) -> Unit, q: DoubleArray, cx: Double, cy: Double, scale: Double
) {
    val quant = 2e5 / (radius * 2)
    val ids = HashMap<Long, Int>(n * 2)
    val vid = IntArray(n * 3)
    for (i in 0 until n * 3) {
        fun k(c: Int) = ((tris[i * 3 + c] * quant).roundToInt().toLong() and 0x1fffff)
        val key = (k(0) shl 42) or (k(1) shl 21) or k(2)
        vid[i] = ids.getOrPut(key) { ids.size }
    }
    val fn = DoubleArray(n * 3)
    for (f in 0 until n) {
        val o = f * 9
        val ax = (tris[o + 3] - tris[o]).toDouble(); val ay = (tris[o + 4] - tris[o + 1]).toDouble(); val az = (tris[o + 5] - tris[o + 2]).toDouble()
        val bx = (tris[o + 6] - tris[o]).toDouble(); val by = (tris[o + 7] - tris[o + 1]).toDouble(); val bz = (tris[o + 8] - tris[o + 2]).toDouble()
        val x = ay * bz - az * by; val y = az * bx - ax * bz; val z = ax * by - ay * bx; val l = sqrt(x * x + y * y + z * z).takeIf { it > 0 } ?: 1.0
        fn[f * 3] = x / l; fn[f * 3 + 1] = y / l; fn[f * 3 + 2] = z / l
    }
    val sharp = cos(Math.toRadians(28.0))
    val nV = ids.size.toLong()
    // per edge: the first face, its two corners, and how many faces share it (as a packed long: face, count)
    val seen = HashMap<Long, LongArray>(n * 2)
    val lines = ArrayList<IntArray>()
    for (f in 0 until n) for (k in 0..2) {
        val i = f * 3 + k; val j = f * 3 + (k + 1) % 3
        val a = vid[i].toLong(); val b = vid[j].toLong()
        if (a == b) continue
        val key = if (a < b) a * nV + b else b * nV + a
        val e = seen[key]
        if (e == null) seen[key] = longArrayOf(f.toLong(), i.toLong(), j.toLong(), 1)
        else {
            e[3]++
            val g = e[0].toInt()
            if (e[3] == 2L && fn[g * 3] * fn[f * 3] + fn[g * 3 + 1] * fn[f * 3 + 1] + fn[g * 3 + 2] * fn[f * 3 + 2] < sharp) lines.add(intArrayOf(e[1].toInt(), e[2].toInt()))
        }
    }
    for (e in seen.values) if (e[3] == 1L) lines.add(intArrayOf(e[1].toInt(), e[2].toInt()))
    val dark = mix(0, color, 0.28)
    val bias = (radius * 0.004).toFloat()
    for ((i, j) in lines) {
        project(i); val ax = cx + scale * q[0]; val ay = cy - scale * q[1]; val ad = q[2]
        project(j); val bx = cx + scale * q[0]; val by = cy - scale * q[1]; val bd = q[2]
        val steps = max(1, ceil(max(abs(bx - ax), abs(by - ay))).toInt())
        for (s in 0..steps) {
            val t = s.toDouble() / steps
            val x = (ax + (bx - ax) * t).toInt(); val y = (ay + (by - ay) * t).toInt(); val d = (ad + (bd - ad) * t).toFloat()
            for (oy in 0 until ss / 2 + 1) for (ox in 0 until ss / 2 + 1) {
                val px = x + ox; val py = y + oy
                if (px !in 0 until W || py !in 0 until H) continue
                val at = py * W + px
                if (d <= zbuf[at] + bias) cbuf[at] = dark
            }
        }
    }
}
