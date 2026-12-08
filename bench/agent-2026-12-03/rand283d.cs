// Unbuffered (FILE_FLAG_NO_BUFFERING) random reads: true device, no OS cache.
// Buffer from VirtualAlloc (page-aligned), offsets aligned to 4096 (covers 512B and 4K sectors).
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

class Rand283d
{
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern IntPtr CreateFileW(string name, uint access, uint share, IntPtr sec,
        uint disp, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool ReadFile(IntPtr h, IntPtr buf, uint toRead, out uint got, IntPtr ov);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetFilePointerEx(IntPtr h, long dist, out long newPtr, uint origin);
    [DllImport("kernel32.dll")]
    static extern IntPtr VirtualAlloc(IntPtr addr, UIntPtr size, uint type, uint protect);
    [DllImport("kernel32.dll")]
    static extern bool VirtualFree(IntPtr addr, UIntPtr size, uint type);

    static void Main(string[] args)
    {
        string path = args.Length > 0 ? args[0] : @"J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18\ngram_embedding.safetensors";
        int threads = args.Length > 1 ? int.Parse(args[1]) : 16;
        int per = args.Length > 2 ? int.Parse(args[2]) : 2000;
        int size = 20480; // 5 * 4096, ~= one PLE row (20482 B)
        long max = new FileInfo(path).Length - size;

        var sw = System.Diagnostics.Stopwatch.StartNew();
        Parallel.For(0, threads, t =>
        {
            IntPtr h = CreateFileW(path, 0x80000000, 0x00000003, IntPtr.Zero, 3,
                0x20000000 | 0x10000000, IntPtr.Zero); // NO_BUFFERING | RANDOM_ACCESS
            if (h == (IntPtr)(-1)) { Console.WriteLine("CreateFile failed err " + Marshal.GetLastWin32Error()); return; }
            IntPtr buf = VirtualAlloc(IntPtr.Zero, (UIntPtr)size, 0x3000 /*RESERVE|COMMIT*/, 0x04 /*READ*/);
            for (int i = 0; i < per; i++)
            {
                long off = ((long)t * per + i) * 7919 % max;
                off -= off % 4096;
                long np;
                if (!SetFilePointerEx(h, off, out np, 0)) { Console.WriteLine("seek failed err " + Marshal.GetLastWin32Error()); break; }
                uint got;
                if (!ReadFile(h, buf, (uint)size, out got, IntPtr.Zero)) { Console.WriteLine("read failed err " + Marshal.GetLastWin32Error() + " at off " + off); break; }
            }
            VirtualFree(buf, UIntPtr.Zero, 0x8000 /*RELEASE*/);
            CloseHandle(h);
        });
        double s = sw.Elapsed.TotalSeconds;
        double mb = (double)threads * per * size / 1048576.0;
        Console.WriteLine(string.Format("direct rand {0}x{1} reads of {2} B: {3:F1} MB in {4:F2} s = {5:F1} MB/s, {6:F0} IOPS", threads, per, size, mb, s, mb / s, threads * per / s));
    }
}
