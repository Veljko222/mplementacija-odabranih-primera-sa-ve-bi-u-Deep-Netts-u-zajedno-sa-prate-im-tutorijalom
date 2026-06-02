package org.example.methods;

import deepnetts.net.FeedForwardNetwork;

import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import static java.nio.file.Files.readAllLines;
import static org.example.LinearRegressionDeepNetts.*;

public class Predictions {

    public static float predict(FeedForwardNetwork neuralNet, float x) {
        neuralNet.setInput(new float[]{x});
        float[] output = neuralNet.getOutput();
        return output[0];
    }

    public static void createPredictionsCsv(FeedForwardNetwork neuralNet, String filePath) throws IOException {
        try (FileWriter writer = new FileWriter(filePath)) {
            writer.write("x,y_true,y_pred\n");

            Random random = new Random(42);

            for (int i = 0; i < DATA_SIZE; i++) {
                double x = i * 0.1;
                double noise = random.nextGaussian() * NOISE_LEVEL;
                double yTrue = TRUE_W * x + TRUE_B + noise;
                float yPred = predict(neuralNet, (float) x);

                writer.write(x + "," + yTrue + "," + yPred + "\n");
            }
        }
    }

    public static double calculateMSEFromPredictions(String filePath) throws IOException {
        List<String> lines = readAllLines(Path.of(filePath));

        double sumSquaredError = 0.0;
        int count = 0;

        for (int i = 1; i < lines.size(); i++) {
            String[] parts = lines.get(i).split(",");

            double yTrue = Double.parseDouble(parts[1]);
            double yPred = Double.parseDouble(parts[2]);

            double error = yTrue - yPred;
            sumSquaredError += error * error;
            count++;
        }

        return sumSquaredError / count;
    }

    public static double calculateR2FromPredictions(String filePath) throws IOException {
        List<String> lines = readAllLines(Path.of(filePath));

        double sumY = 0.0;
        int count = 0;

        for (int i = 1; i < lines.size(); i++) {
            String[] parts = lines.get(i).split(",");
            double yTrue = Double.parseDouble(parts[1]);

            sumY += yTrue;
            count++;
        }

        double meanY = sumY / count;

        double ssTotal = 0.0;
        double ssResidual = 0.0;

        for (int i = 1; i < lines.size(); i++) {
            String[] parts = lines.get(i).split(",");

            double yTrue = Double.parseDouble(parts[1]);
            double yPred = Double.parseDouble(parts[2]);

            ssTotal += Math.pow(yTrue - meanY, 2);
            ssResidual += Math.pow(yTrue - yPred, 2);
        }
        return 1 - (ssResidual / ssTotal);
    }
}
