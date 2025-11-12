using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace TrashClassifier
{
    class Program
    {
        static void Main(string[] args)
        {
            var mlContext = new MLContext();

            // === Path dataset ===
            string assetsPath = Path.Combine(Environment.CurrentDirectory, "assets");
            string imagesFolder = Path.Combine(assetsPath, "inputs", "images");
            Console.WriteLine($"📁 Dataset path: {imagesFolder}");

            // === Preload gambar biar gak lama ===
var allImages = new List<ImageData>();
var classDirs = Directory.GetDirectories(imagesFolder);

foreach (var classDir in classDirs)
{
    var images = Directory.GetFiles(classDir, "*", SearchOption.TopDirectoryOnly);

    foreach (var img in images.Take(250)) // <— ambil 10 gambar per kelas biar cepat
    {
        // Cek file bisa dibaca
        using (var fs = new FileStream(img, FileMode.Open, FileAccess.Read))
        {
            var buffer = new byte[64];
            fs.Read(buffer, 0, buffer.Length);
        }

        allImages.Add(new ImageData
        {
            ImagePath = img,
            Label = Path.GetFileName(classDir)
        });
    }
}

// === Load ke ML.NET ===
var imageData = mlContext.Data.LoadFromEnumerable(allImages);


            foreach (var classDir in classDirs)
            {
                var images = Directory.GetFiles(classDir, "*", SearchOption.TopDirectoryOnly);

                foreach (var img in images)
                {
                    allImages.Add(new ImageData
                    {
                        ImagePath = img,
                        Label = Path.GetFileName(classDir)
                    });
                }

                Console.WriteLine($"{Path.GetFileName(classDir)} → {images.Length} gambar diambil");
            }

            Console.WriteLine($"Total gambar yang digunakan: {allImages.Count}");

            // === Load data ke ML.NET ===
            Console.WriteLine("Memuat data ke ML.NET...");
            var data = mlContext.Data.LoadFromEnumerable(allImages);

            Console.WriteLine("Mengacak urutan data...");
            var shuffled = mlContext.Data.ShuffleRows(data);

            Console.WriteLine("Membagi data train/test...");
            var split = mlContext.Data.TrainTestSplit(shuffled, testFraction: 0.2);

            // === Pipeline ringan TANPA TensorFlow ===
            Console.WriteLine("Menyusun pipeline transformasi data...");

            var pipeline = mlContext.Transforms.LoadImages(
                    outputColumnName: "input",
                    imageFolder: imagesFolder,
                    inputColumnName: nameof(ImageData.ImagePath))
                .Append(mlContext.Transforms.ResizeImages(
                    outputColumnName: "input",
                    imageWidth: 16,     
                    imageHeight: 16,   
                    inputColumnName: "input"))
                .Append(mlContext.Transforms.ExtractPixels(
                    outputColumnName: "Features",
                    inputColumnName: "input",
                    interleavePixelColors: true,
                    scaleImage: 1f / 255f))
                .Append(mlContext.Transforms.Conversion.MapValueToKey(
                    outputColumnName: "LabelKey",
                    inputColumnName: "Label"))
                .Append(mlContext.MulticlassClassification.Trainers
                    .LbfgsMaximumEntropy(
                        labelColumnName: "LabelKey",
                        featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            // === Train model ===
            Console.WriteLine("Mulai training model ringan...");
            var model = pipeline.Fit(split.TrainSet);
            Console.WriteLine("Training selesai!");

            // === Evaluasi ===
            Console.WriteLine("Mengevaluasi performa model...");
            var predictions = model.Transform(split.TestSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "LabelKey");

            Console.WriteLine($"Akurasi: {metrics.MicroAccuracy:P2}");
            Console.WriteLine($"Log-loss: {metrics.LogLoss:F4}");

            // === Simpan model ===
            Console.WriteLine("Menyimpan model ke file...");
            string modelPath = Path.Combine(assetsPath, "trashModelLite.zip");
            mlContext.Model.Save(model, split.TrainSet.Schema, modelPath);
            Console.WriteLine($"Model disimpan di: {modelPath}");

            Console.WriteLine("🎉 Semua proses selesai!");
        }
    }

    public class ImageData
    {
        [LoadColumn(0)] public string? ImagePath { get; set; }
        [LoadColumn(1)] public string? Label { get; set; }
    }
}
