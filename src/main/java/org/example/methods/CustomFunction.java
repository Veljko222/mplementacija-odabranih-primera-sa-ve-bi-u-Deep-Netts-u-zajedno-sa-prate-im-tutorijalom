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
import java.util.Random;

import static org.example.LinearRegressionDeepNetts.DATA_SIZE;

public class CustomFunction {

    public static void generateCustomDataCsv(
            String filePath,
            double k,
            double n,
            double noiseLevel
    ) throws IOException {
        Random random = new Random(42);

        try (FileWriter writer = new FileWriter(filePath)) {
            writer.write("x,y\n");

            for (int i = 0; i < DATA_SIZE; i++) {
                double x = i * 0.1;
                double noise = random.nextGaussian() * noiseLevel;
                double y = k * x + n + noise;

                writer.write(x + "," + y + "\n");
            }
        }
    }

    public static void runCustomFunctionExperiment(String outputPath) throws IOException {
        double[][] experiments = {
                {2.0, 1.0, 0.8},
                {3.0, 5.0, 0.8},
                {-1.5, 2.0, 0.8},
                {2.0, 1.0, 1.5},
                {2.0, 1.0, 2.5}
        };

        try (FileWriter writer = new FileWriter(outputPath)) {
            writer.write("k,n,noise,mse,r2,prediction_x12\n");

            for (int i = 0; i < experiments.length; i++) {
                double k = experiments[i][0];
                double n = experiments[i][1];
                double noise = experiments[i][2];

                String dataPath = "output/custom_data_" + (i + 1) + ".csv";

                generateCustomDataCsv(dataPath, k, n, noise);

                DataSet trainingSet = DataSets.readCsv(dataPath, 1, 1, true, ",");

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

                model.train(trainingSet);

                double mse = LossCurve.calculateMSEFromDataFile(model, dataPath);
                double r2 = LossCurve.calculateR2FromDataFile(model, dataPath);
                float predictionFor12 = Predictions.predict(model, 12.0f);

                writer.write(k + "," + n + "," + noise + "," + mse + "," + r2 + "," + predictionFor12 + "\n");

                System.out.println("k: " + k
                        + " | n: " + n
                        + " | noise: " + noise
                        + " | MSE: " + mse
                        + " | R2: " + r2
                        + " | Predikcija x=12: " + predictionFor12);
            }
        }
    }
}
