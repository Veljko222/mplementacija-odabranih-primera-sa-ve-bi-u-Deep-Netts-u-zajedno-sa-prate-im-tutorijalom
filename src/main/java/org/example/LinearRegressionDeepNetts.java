package org.example;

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
import java.util.Random;

import static org.example.methods.CustomFunction.runCustomFunctionExperiment;
import static org.example.methods.DataGenerator.generateDataCsv;
import static org.example.methods.LerningRate.runLearningRateExperiment;
import static org.example.methods.LossCurve.runEpochExperiment;
import static org.example.methods.Outliers.runOutlierExperiment;
import static org.example.methods.TrainTest.runTrainTestExperiment;

import  org.example.methods.Predictions;

import org.example.methods.LossCurve;

import org.example.methods.Predictions;

public class LinearRegressionDeepNetts {

    public static final int DATA_SIZE = 100;
    public static final double TRUE_W = 2.0;
    public static final double TRUE_B = 1.0;
    public static final double NOISE_LEVEL = 0.8;

    public static void main(String[] args) throws IOException {
        new File("output").mkdirs();

        // 1. Postavljanje seed-a
        Random random = new Random(42);

        // 2. Generisanje sintetičkih podataka i čuvanje u CSV
        generateDataCsv("output/data.csv", random);

        // 3. Učitavanje podataka iz CSV fajla
        // 1 input kolona: x
        // 1 output kolona: y
        // true znači da CSV ima header: x,y
        DataSet trainingSet = DataSets.readCsv("output/data.csv", 1, 1, true, ",");

        // 4. Definisanje modela
        FeedForwardNetwork neuralNet = FeedForwardNetwork.builder()
                .addInputLayer(1)
                .addOutputLayer(1, ActivationType.LINEAR)
                .lossFunction(LossType.MEAN_SQUARED_ERROR)
                .randomSeed(42)
                .build();

        System.out.println("Model pre treninga:");
        System.out.println(neuralNet);

        // 5. Definisanje optimizacionog algoritma i trening parametara
        BackpropagationTrainer trainer = neuralNet.getTrainer();
        trainer.setOptimizer(OptimizerType.SGD);
        trainer.setLearningRate(0.01f);
        trainer.setMaxEpochs(1000);
        trainer.setMaxError(0.000001f);

        // 6. Trening modela
        neuralNet.train(trainingSet);

        // 7. Predikcije i računanje MSE
        Predictions.createPredictionsCsv(neuralNet, "output/predictions.csv");
        //createLossCurveCsv("output/data.csv", "output/loss.csv");

        double mse =  Predictions.calculateMSEFromPredictions("output/predictions.csv");
        double r2 =  Predictions.calculateR2FromPredictions("output/predictions.csv");

        System.out.println();
        System.out.println("Rezultati:");
        System.out.println("MSE: " + mse);
        System.out.println("R2: " + r2);

        // 8. Predikcija za novu vrednost x = 12
        float predictionFor12 =  Predictions.predict(neuralNet, 12.0f);
        System.out.println("Predikcija za x = 12: " + predictionFor12);

        System.out.println();
        System.out.println("Eksperiment 1: Promena greške kroz različit broj epoha");

        runEpochExperiment("output/data.csv", "output/epoch_experiment.csv");

        System.out.println();
        System.out.println("Eksperiment 2: Uticaj learning rate-a");

        runLearningRateExperiment("output/data.csv", "output/learning_rate_experiment.csv");

        System.out.println();
        System.out.println("Eksperiment 3: Promena funkcije y = kx + n i nivoa šuma");

        runCustomFunctionExperiment("output/custom_function_experiment.csv");

        System.out.println();
        System.out.println("Eksperiment 4: Uticaj outliera");

        runOutlierExperiment("output/outlier_experiment.csv");

        System.out.println();
        System.out.println("Eksperiment 5: Train/Test podela");

        runTrainTestExperiment(
                "output/data.csv",
                "output/train_test_results.csv",
                "output/test_predictions.csv"
        );



        System.out.println();
        System.out.println("CSV fajlovi su generisani u folderu output:");
        System.out.println("- output/data.csv");
        System.out.println("- output/predictions.csv");
    }

}