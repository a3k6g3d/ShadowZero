// 16-thread random 20,482-byte reads of ngram_embedding.safetensors, like the PLE row path.
using System;
using System.IO;
using System.Threading.Tasks;

class Rand283
{
    static void Main(string[] args)
    {
        string path = args.Length > 0 ? args[0] : @"J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18\ngram_embedding.safetensors";
        int threads = args.Length > 1 ? int.Parse(args[1]) : 16;
        int per = args.Length > 2 ? int.Parse(args[2]) : 256;   // reads per thread
        int size = args.Length > 3 ? int.Parse(args[3]) : 20482;
        long max = new FileInfo(path).Length - size;

        var sw = System.Diagnostics.Stopwatch.StartNew();
        Parallel.For(0, threads, t =>
        {
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, size, FileOptions.SequentialScan))
            {
                byte[] buf = new byte[size];
                for (int i = 0; i < per; i++)
                {
                    long off = ((long)t * per + i) * 7919 % max;
                    off -= off % 2;
                    fs.Seek(off, SeekOrigin.Begin);
                    int got = 0;
                    while (got < size) got += fs.Read(buf, got, size - got);
                }
            }
        });
        double s = sw.Elapsed.TotalSeconds;
        double mb = (double)threads * per * size / 1048576.0;
        Console.WriteLine(string.Format("rand {0}x{1} reads of {2} B: {3:F1} MB in {4:F2} s = {5:F1} MB/s, {6:F0} IOPS", threads, per, size, mb, s, mb / s, threads * per / s));
    }
}
