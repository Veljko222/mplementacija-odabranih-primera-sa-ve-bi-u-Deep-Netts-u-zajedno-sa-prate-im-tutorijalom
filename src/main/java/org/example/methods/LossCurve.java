package org.example.methods;

import deepnetts.data.DataSets;
import deepnetts.net.FeedForwardNetwork;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.loss.LossType;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.net.train.opt.OptimizerType;

import javax.visrec.ml.data.DataSet;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;

import static org.example.methods.Predictions.calculateMSEFromPredictions;
import org.example.methods.Predictions;

public class LossCurve {
    public static double calculateMSEFromDataFile(
            FeedForwardNetwork model,
            String dataPath
    ) throws IOException {
        java.util.List<String> lines = java.nio.file.Files.readAllLines(java.nio.file.Path.of(dataPath));

        double sumSquaredError = 0.0;
        int count = 0;

        for (int i = 1; i < lines.size(); i++) {
            String[] parts = lines.get(i).split(",");

            double x = Double.parseDouble(parts[0]);
            double yTrue = Double.parseDouble(parts[1]);

            double yPred = Predictions.predict(model, (float) x);

            double error = yTrue - yPred;
            sumSquaredError += error * error;
            count++;
        }

        return sumSquaredError / count;
    }

    public static double calculateR2FromDataFile(
            FeedForwardNetwork model,
            String dataPath
    ) throws IOException {
        java.util.List<String> lines = java.nio.file.Files.readAllLines(java.nio.file.Path.of(dataPath));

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

            double x = Double.parseDouble(parts[0]);
            double yTrue = Double.parseDouble(parts[1]);

            double yPred = Predictions.predict(model, (float) x);

            ssTotal += Math.pow(yTrue - meanY, 2);
            ssResidual += Math.pow(yTrue - yPred, 2);
        }

        return 1 - (ssResidual / ssTotal);
    }

    public static void runEpochExperiment(String dataPath, String outputPath) throws IOException {
        int[] epochValues = {1, 5, 10, 50, 100, 300, 500, 1000};

        DataSet trainingSet = DataSets.readCsv(dataPath, 1, 1, true, ",");

        try (FileWriter writer = new FileWriter(outputPath)) {
            writer.write("epochs,mse,r2,prediction_x12\n");

            for (int epochs : epochValues) {
                FeedForwardNetwork model = FeedForwardNetwork.builder()
                        .addInputLayer(1)
                        .addOutputLayer(1, ActivationType.LINEAR)
                        .lossFunction(LossType.MEAN_SQUARED_ERROR)
                        .randomSeed(42)
                        .build();

                BackpropagationTrainer trainer = model.getTrainer();
                trainer.setOptimizer(OptimizerType.SGD);
                trainer.setLearningRate(0.01f);
                trainer.setMaxEpochs(epochs);
                trainer.setMaxError(0.000001f);

                model.train(trainingSet);

                double mse = calculateMSEFromDataFile(model, dataPath);
                double r2 = calculateR2FromDataFile(model, dataPath);
                float predictionFor12 = Predictions.predict(model, 12.0f);

                writer.write(epochs + "," + mse + "," + r2 + "," + predictionFor12 + "\n");

                System.out.println("Epohe: " + epochs
                        + " | MSE: " + mse
                        + " | R2: " + r2
                        + " | Predikcija x=12: " + predictionFor12);
            }
        }
    }

}
