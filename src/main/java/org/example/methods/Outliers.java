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

import static org.example.LinearRegressionDeepNetts.*;

public class Outliers {

    public static void generateDataWithOutliersCsv(String filePath) throws IOException {
        Random random = new Random(42);

        try (FileWriter writer = new FileWriter(filePath)) {
            writer.write("x,y\n");

            for (int i = 0; i < DATA_SIZE; i++) {
                double x = i * 0.1;
                double noise = random.nextGaussian() * NOISE_LEVEL;
                double y = TRUE_W * x + TRUE_B + noise;

                if (i == 15 || i == 40 || i == 70 || i == 90) {
                    y += 12;
                }

                writer.write(x + "," + y + "\n");
            }
        }
    }

    public static void runSingleDatasetOutlierExperiment(
            String dataPath,
            String datasetName,
            FileWriter writer
    ) throws IOException {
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

        writer.write(datasetName + "," + mse + "," + r2 + "," + predictionFor12 + "\n");

        System.out.println(datasetName
                + " | MSE: " + mse
                + " | R2: " + r2
                + " | Predikcija x=12: " + predictionFor12);
    }

    public static void runOutlierExperiment(String outputPath) throws IOException {
        String normalDataPath = "output/data.csv";
        String outlierDataPath = "output/data_with_outliers.csv";

        generateDataWithOutliersCsv(outlierDataPath);

        try (FileWriter writer = new FileWriter(outputPath)) {
            writer.write("dataset,mse,r2,prediction_x12\n");

            runSingleDatasetOutlierExperiment(
                    normalDataPath,
                    "normalni_podaci",
                    writer
            );

            runSingleDatasetOutlierExperiment(
                    outlierDataPath,
                    "podaci_sa_outlierima",
                    writer
            );
        }
    }
}
