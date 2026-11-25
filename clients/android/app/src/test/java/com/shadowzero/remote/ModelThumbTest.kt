package com.shadowzero.remote

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** The model cards' previews: the mesh readers and the software renderer. */
class ModelThumbTest {
    /** A box from (0,0,0) to (a,b,c), twelve triangles. */
    private fun box(a: Float, b: Float, c: Float): FloatArray {
        val v = arrayOf(floatArrayOf(0f, 0f, 0f), floatArrayOf(a, 0f, 0f), floatArrayOf(a, b, 0f), floatArrayOf(0f, b, 0f),
            floatArrayOf(0f, 0f, c), floatArrayOf(a, 0f, c), floatArrayOf(a, b, c), floatArrayOf(0f, b, c))
        val quads = listOf(intArrayOf(0, 3, 2, 1), intArrayOf(4, 5, 6, 7), intArrayOf(0, 1, 5, 4), intArrayOf(1, 2, 6, 5), intArrayOf(2, 3, 7, 6), intArrayOf(3, 0, 4, 7))
        val out = ArrayList<Float>()
        for (q in quads) for (t in listOf(intArrayOf(q[0], q[1], q[2]), intArrayOf(q[0], q[2], q[3]))) for (i in t) v[i].forEach { out.add(it) }
        return out.toFloatArray()
    }

    private fun binaryStl(t: FloatArray): ByteArray {
        val n = t.size / 9
        val b = ByteBuffer.allocate(84 + 50 * n).order(ByteOrder.LITTLE_ENDIAN)
        b.position(80); b.putInt(n)
        for (f in 0 until n) { repeat(3) { b.putFloat(0f) }; for (k in 0 until 9) b.putFloat(t[f * 9 + k]); b.putShort(0) }
        return b.array()
    }

    @Test
    fun readsBinaryAndAsciiStlAndObj() {
        val t = box(30f, 20f, 10f)
        assertArrayEquals(t, parseMesh("part.stl", binaryStl(t)), 0f)
        val ascii = "solid x\n facet normal 0 0 1\n  outer loop\n   vertex 0 0 0\n   vertex 1 0 0\n   vertex 1e1 2.5 -3\n  endloop\n endfacet\nendsolid x\n"
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 10f, 2.5f, -3f), parseMesh("a.STL", ascii.toByteArray()), 0f)
        // a quad face splits in two; a negative index counts back from the last vertex
        val obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\nf -4 -3 -1\n"
        val m = parseMesh("q.obj", obj.toByteArray())
        assertEquals(27, m.size)
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 1f, 1f, 0f, 0f, 1f, 0f), m.copyOfRange(9, 18), 0f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun aFileWithoutTrianglesIsRefused() {
        parseMesh("x.stl", "not a mesh".toByteArray())
    }

    @Test
    fun aBoxIsDrawnShadedCentredAndOutlined() {
        val w = 240; val h = 150
        val px = renderMesh(box(30f, 20f, 10f), w, h)
        assertEquals(w * h, px.size)
        fun isBg(x: Int, y: Int) = px[y * w + x] and 0xffffff == cardBackground(x, y, w, h)
        assertTrue("the corners are background", isBg(0, 0) && isBg(w - 1, h - 1))
        assertTrue("the middle is the model", !isBg(w / 2, h / 2))
        var x0 = w; var x1 = 0; var y0 = h; var y1 = 0
        val tones = HashSet<Int>()
        for (y in 0 until h) for (x in 0 until w) if (!isBg(x, y)) {
            x0 = minOf(x0, x); x1 = maxOf(x1, x); y0 = minOf(y0, y); y1 = maxOf(y1, y)
            val c = px[y * w + x]
            tones.add((((c shr 16) and 255) + ((c shr 8) and 255) + (c and 255)) / 24)
        }
        assertTrue("it fills most of the frame: $x0..$x1 x $y0..$y1", (x1 - x0) > w * 0.7 || (y1 - y0) > h * 0.7)
        assertTrue("it keeps a margin", x0 > 2 && y0 > 2 && x1 < w - 3 && y1 < h - 3)
        assertTrue("three faces in three tones, plus dark edges: $tones", tones.size >= 4)
        // the top face (the brightest light comes from above) is lighter than the sides
        val top = px[(h * 0.35).toInt() * w + w / 2]
        val side = px[(h * 0.78).toInt() * w + (w * 0.42).toInt()]
        fun lum(c: Int) = ((c shr 16) and 255) + ((c shr 8) and 255) + (c and 255)
        assertTrue("top ${lum(top)} side ${lum(side)}", lum(top) > lum(side))
    }

    @Test
    fun aLargeMeshDrawsInReasonableTime() {
        // a sphere of 2 x 400 x 250 = 200,000 triangles
        val nu = 400; val nv = 250
        fun p(i: Int, j: Int): FloatArray { val u = 2 * PI * i / nu; val v = PI * j / nv; return floatArrayOf((sin(v) * cos(u)).toFloat(), (sin(v) * sin(u)).toFloat(), cos(v).toFloat()) }
        val t = FloatArray(nu * nv * 18)
        var o = 0
        for (i in 0 until nu) for (j in 0 until nv) for (q in listOf(p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j), p(i + 1, j + 1), p(i, j + 1))) { q.copyInto(t, o); o += 3 }
        val t0 = System.currentTimeMillis()
        val px = renderMesh(t, 720, 450)
        val ms = System.currentTimeMillis() - t0
        println("200,000 triangles drawn at 720 x 450 in $ms ms")
        assertTrue("took $ms ms", ms < 8000)
        assertTrue(px[225 * 720 + 360] and 0xffffff != cardBackground(360, 225, 720, 450))
    }
}
