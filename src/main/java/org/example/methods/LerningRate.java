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

import org.example.methods.LossCurve;

public class LerningRate {

    public static void runLearningRateExperiment(String dataPath, String outputPath) throws IOException {
        float[] learningRates = {0.0001f, 0.001f, 0.01f, 0.05f, 0.1f};

        DataSet trainingSet = DataSets.readCsv(dataPath, 1, 1, true, ",");

        try (FileWriter writer = new FileWriter(outputPath)) {
            writer.write("learning_rate,mse,r2,prediction_x12\n");

            for (float learningRate : learningRates) {
                FeedForwardNetwork model = FeedForwardNetwork.builder()
                        .addInputLayer(1)
                        .addOutputLayer(1, ActivationType.LINEAR)
                        .lossFunction(LossType.MEAN_SQUARED_ERROR)
                        .randomSeed(42)
                        .build();

                BackpropagationTrainer trainer = model.getTrainer();
                trainer.setOptimizer(OptimizerType.SGD);
                trainer.setLearningRate(learningRate);
                trainer.setMaxEpochs(1000);
                trainer.setMaxError(0.000001f);

                model.train(trainingSet);

                double mse = LossCurve.calculateMSEFromDataFile(model, dataPath);
                double r2 = LossCurve.calculateR2FromDataFile(model, dataPath);
                float predictionFor12 = Predictions.predict(model, 12.0f);

                writer.write(learningRate + "," + mse + "," + r2 + "," + predictionFor12 + "\n");

                System.out.println("Learning rate: " + learningRate
                        + " | MSE: " + mse
                        + " | R2: " + r2
                        + " | Predikcija x=12: " + predictionFor12);
            }
        }
    }
}
