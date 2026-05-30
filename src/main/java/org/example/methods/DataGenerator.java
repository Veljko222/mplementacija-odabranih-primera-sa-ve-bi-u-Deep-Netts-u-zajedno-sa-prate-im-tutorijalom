package org.example.methods;

import java.io.FileWriter;
import java.io.IOException;
import java.util.Random;

import static org.example.LinearRegressionDeepNetts.*;

public class DataGenerator {

    public static void generateDataCsv(String filePath, Random random) throws IOException {
        try (FileWriter writer = new FileWriter(filePath)) {
            writer.write("x,y\n");

            for (int i = 0; i < DATA_SIZE; i++) {
                double x = i * 0.1;
                double noise = random.nextGaussian() * NOISE_LEVEL;
                double y = TRUE_W * x + TRUE_B + noise;

                writer.write(x + "," + y + "\n");
            }
        }
    }
}
