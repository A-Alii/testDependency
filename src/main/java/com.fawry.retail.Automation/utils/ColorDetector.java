package com.fawry.retail.Automation.utils;

import org.bytedeco.opencv.opencv_core.*;
import org.openqa.selenium.WebElement;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.HashMap;
import java.util.Map;

import static org.bytedeco.opencv.global.opencv_core.*;
import static org.bytedeco.opencv.global.opencv_imgproc.*;
import static org.bytedeco.opencv.global.opencv_imgcodecs.*;

public class ColorDetector {

    /**
     * Takes a full-screen screenshot File, crops to the given element's bounds,
     * thresholds text vs background, then prints average text & background colors.
     */
    public String detectElementColor(WebElement element, File screenshot) throws IOException {
        // Crop out the element from the AWT BufferedImage
        BufferedImage fullImg = ImageIO.read(screenshot);
        int x = element.getLocation().getX();
        int y = element.getLocation().getY();
        int w = element.getSize().getWidth();
        int h = element.getSize().getHeight();
        BufferedImage elmImg = fullImg.getSubimage(x, y, w, h);

        // Persist for OpenCV to read
        File tmp = new File("test-output/element_screenshot.png");
        ImageIO.write(elmImg, "png", tmp);

        // Load with OpenCV
        Mat image = imread(tmp.getAbsolutePath());
        if (image.empty()) {
            throw new IOException("Could not load Mat from " + tmp.getAbsolutePath());
        }

        // gray + threshold
        Mat gray = new Mat();
        Mat binary = new Mat();
        cvtColor(image, gray, COLOR_BGR2GRAY);
        threshold(gray, binary, 0, 255, THRESH_BINARY_INV + THRESH_OTSU);

        // mean of text-mask and background-mask
        Scalar textMean = mean(image, binary);
        Mat bgMask = new Mat();
        bitwise_not(binary, bgMask);
        Scalar bgMean = mean(image, bgMask);

        // Convert BGR→RGB ints
        int tR = (int) textMean.get(2), tG = (int) textMean.get(1), tB = (int) textMean.get(0);
        int bR = (int) bgMean.get(2), bG = (int) bgMean.get(1), bB = (int) bgMean.get(0);

        String textColorName = ColorDatabase.getClosestColorName(tR, tG, tB);
        String bgColorName   = ColorDatabase.getClosestColorName(bR, bG, bB);

        System.out.printf("→ BG   avg RGB = (%d,%d,%d) → %s%n", bR, bG, bB, bgColorName);
        return bgColorName;
    }

    // Enhanced nearest-neighbor color name lookup
    public static class ColorDatabase {
        private static final Map<String, int[]> MAP = new HashMap<>();
        static {
            // Basic colors
            MAP.put("Red", new int[]{255, 0, 0});
            MAP.put("Green", new int[]{0, 255, 0});
            MAP.put("Blue", new int[]{0, 0, 255});
            MAP.put("White", new int[]{255, 255, 255});
            MAP.put("Black", new int[]{0, 0, 0});
            MAP.put("Yellow", new int[]{255, 255, 0});
            MAP.put("Cyan", new int[]{0, 255, 255});
            MAP.put("Magenta", new int[]{255, 0, 255});
            MAP.put("Gray", new int[]{128, 128, 128});
            MAP.put("Orange", new int[]{255, 165, 0});
            MAP.put("Purple", new int[]{128, 0, 128});
            MAP.put("Pink", new int[]{255, 192, 203});
            MAP.put("Brown", new int[]{165, 42, 42});
            MAP.put("Teal", new int[]{0, 128, 128});
            MAP.put("DarkPurple", new int[]{30, 0, 75});

            // Additional colors
            MAP.put("Lime", new int[]{0, 255, 0});
            MAP.put("Navy", new int[]{0, 0, 128});
            MAP.put("Olive", new int[]{128, 128, 0});
            MAP.put("Maroon", new int[]{128, 0, 0});
            MAP.put("Violet", new int[]{238, 130, 238});
            MAP.put("Gold", new int[]{255, 215, 0});
            MAP.put("Silver", new int[]{192, 192, 192});
            MAP.put("Beige", new int[]{245, 245, 220});
            MAP.put("Turquoise", new int[]{64, 224, 208});
            MAP.put("Coral", new int[]{255, 127, 127});
            MAP.put("Indigo", new int[]{75, 0, 130});
            MAP.put("Crimson", new int[]{220, 20, 60});
            MAP.put("DarkGreen", new int[]{0, 100, 0});
            MAP.put("LightGray", new int[]{211, 211, 211});
            MAP.put("DarkGray", new int[]{169, 169, 169});
        }

        /**
         * Finds the closest color name to the given RGB values.
         * @param r Red component (0-255)
         * @param g Green component (0-255)
         * @param b Blue component (0-255)
         * @return Name of the closest matching color
         */
        public static String getClosestColorName(int r, int g, int b) {
            if (isInvalidRGB(r, g, b)) {
                return handleEdgeCase(r, g, b);
            }

            String closestColor = "Unknown";
            double minDistance = Double.MAX_VALUE;

            for (Map.Entry<String, int[]> entry : MAP.entrySet()) {
                int[] rgb = entry.getValue();
                double distance = calculateColorDistance(r, g, b, rgb[0], rgb[1], rgb[2]);
                if (distance < minDistance) {
                    minDistance = distance;
                    closestColor = entry.getKey();
                }
            }

            return closestColor;
        }

        /**
         * Calculates Euclidean distance between two colors in RGB space.
         */
        private static double calculateColorDistance(int r1, int g1, int b1, int r2, int g2, int b2) {
            return Math.sqrt(Math.pow(r1 - r2, 2) + Math.pow(g1 - g2, 2) + Math.pow(b1 - b2, 2));
        }

        /**
         * Validates RGB values.
         */
        private static boolean isInvalidRGB(int r, int g, int b) {
            return r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255;
        }

        /**
         * Handles edge cases for invalid or extreme RGB values.
         */
        private static String handleEdgeCase(int r, int g, int b) {
            // Clamp values to valid range
            r = Math.max(0, Math.min(255, r));
            g = Math.max(0, Math.min(255, g));
            b = Math.max(0, Math.min(255, b));

            // Handle grayscale edge cases
            if (r == g && g == b) {
                if (r < 50) return "Black";
                if (r > 200) return "White";
                return "Gray";
            }

            // Fallback to closest color for clamped values
            return getClosestColorName(r, g, b);
        }
    }
}