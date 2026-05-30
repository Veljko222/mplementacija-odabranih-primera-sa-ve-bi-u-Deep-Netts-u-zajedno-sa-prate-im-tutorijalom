package org.example.methods;

import deepnetts.data.DataSets;
import deepnetts.net.FeedForwardNetwork;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.loss.LossType;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.net.train.opt.OptimizerType;

import javax.visrec.ml.data.DataSet;
import java.io.FileWriter;
import java.io.IOException;

public class TrainTest {

    public static void runTrainTestExperiment(String dataPath, String resultsOutputPath, String testPredictionsOutputPath) throws IOException {
        java.util.List<String> allLines = java.nio.file.Files.readAllLines(java.nio.file.Path.of(dataPath));

        java.util.List<String> trainLines = new java.util.ArrayList<>();
        java.util.List<String> testLines = new java.util.ArrayList<>();

        trainLines.add("x,y");
        testLines.add("x,y");

        int dataCount = allLines.size() - 1;
        int trainCount = (int) (dataCount * 0.8);

        for (int i = 1; i < allLines.size(); i++) {
            if (i <= trainCount) {
                trainLines.add(allLines.get(i));
            } else {
                testLines.add(allLines.get(i));
            }
        }

        String tempTrainPath = "output/_temp_train.csv";

        try (FileWriter trainWriter = new FileWriter(tempTrainPath)) {
            for (String line : trainLines) {
                trainWriter.write(line + "\n");
            }
        }

        DataSet trainSet = DataSets.readCsv(tempTrainPath, 1, 1, true, ",");

        FeedForwardNetwork model = FeedForwardNetwork.builder()
                .addInputLayer(1)
                .addOutputLayer(1, ActivationType.LINEAR)
                .lossFunction(LossType.MEAN_SQUARED_ERROR)
                .randomSeed(42)
                .build();

        BackpropagationTrainer trainer = model.getTrainer();
        trainer.setOptimizer(OptimizerType.SGD);
        trainer.setLearningRate(0.001f);
        trainer.setMaxEpochs(1000);
        trainer.setMaxError(0.000001f);

        model.train(trainSet);

        double trainMse = calculateMSEFromLines(model, trainLines);
        double testMse = calculateMSEFromLines(model, testLines);

        double trainR2 = calculateR2FromLines(model, trainLines);
        double testR2 = calculateR2FromLines(model, testLines);

        createTestPredictionsCsv(model, testLines, testPredictionsOutputPath);

        try (FileWriter writer = new FileWriter(resultsOutputPath)) {
            writer.write("dataset,mse,r2\n");
            writer.write("train," + trainMse + "," + trainR2 + "\n");
            writer.write("test," + testMse + "," + testR2 + "\n");
        }

        java.io.File tempTrainFile = new java.io.File(tempTrainPath);
        if (tempTrainFile.exists()) {
            tempTrainFile.delete();
        }

        System.out.println("Train/Test eksperiment:");
        System.out.println("Train MSE: " + trainMse);
        System.out.println("Test MSE: " + testMse);
        System.out.println("Train R2: " + trainR2);
        System.out.println("Test R2: " + testR2);
    }

    public static double calculateMSEFromLines(
            FeedForwardNetwork model,
            java.util.List<String> lines
    ) {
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

    public static double calculateR2FromLines(
            FeedForwardNetwork model,
            java.util.List<String> lines
    ) {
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

    public static void createTestPredictionsCsv(
            FeedForwardNetwork model,
            java.util.List<String> testLines,
            String outputPath
    ) throws IOException {
        try (FileWriter writer = new FileWriter(outputPath)) {
            writer.write("x,y_true,y_pred\n");

            for (int i = 1; i < testLines.size(); i++) {
                String[] parts = testLines.get(i).split(",");

                double x = Double.parseDouble(parts[0]);
                double yTrue = Double.parseDouble(parts[1]);
                double yPred = Predictions.predict(model, (float) x);

                writer.write(x + "," + yTrue + "," + yPred + "\n");
            }
        }
    }
}
