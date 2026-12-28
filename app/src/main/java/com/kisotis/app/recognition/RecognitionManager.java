

package com.kisotis.app.recognition;

import android.util.Log;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class RecognitionManager {

    private static final String TAG = "KisotiRecognition";

    private static final int SAMPLE_RATE = 16000;
    private static final int SEGMENT_SECONDS = 4;
    private static final int SEGMENT_SAMPLES =
            SAMPLE_RATE * SEGMENT_SECONDS;

    private static final int MEL_BINS = 80;

    private static final String MODEL_FILE =
            "weights/nano_edge_asr_v2_fp32.onnx";

    private static final String TOKENIZER_FILE =
            "tokenizer/bpe1024.model";

    private static final String AED_FILE =
            "weights/nano_edge_asr_aed_int8.onnx";

    private OrtEnvironment environment;
    private OrtSession encoderSession;

    private MelFeatureExtractor featureExtractor;
    private SentencePieceDecoder sentencePieceDecoder;
    private AedRescorer aedRescorer;

    private final CtcBeamSearch beamSearch =
            new CtcBeamSearch();

    private final short[] audioBuffer =
            new short[SEGMENT_SAMPLES];

    private int bufferedSamples = 0;

    private volatile boolean initialized = false;

    private String lastError = "";

    public synchronized boolean initialize(String modelDirectory) {

        release();

        try {
            File root = new File(modelDirectory);

            File encoderFile = new File(root, MODEL_FILE);
            File tokenizerFile = new File(root, TOKENIZER_FILE);
            File aedFile = new File(root, AED_FILE);

            if (!encoderFile.exists() || encoderFile.length() == 0) {
                throw new Exception(
                        "FP32 encoder model not found: "
                                + encoderFile.getAbsolutePath()
                );
            }

            if (!tokenizerFile.exists() || tokenizerFile.length() == 0) {
                throw new Exception("Tokenizer file not found");
            }

            if (!aedFile.exists() || aedFile.length() == 0) {
                throw new Exception("AED model file not found");
            }

            environment = OrtEnvironment.getEnvironment();

            OrtSession.SessionOptions options =
                    new OrtSession.SessionOptions();

            try {
                encoderSession = environment.createSession(
                        encoderFile.getAbsolutePath(),
                        options
                );
            } finally {
                options.close();
            }

            verifyEncoderModel();

            featureExtractor = new MelFeatureExtractor();

            sentencePieceDecoder = new SentencePieceDecoder();

            if (!sentencePieceDecoder.initialize(
                    tokenizerFile.getAbsolutePath())) {
                throw new Exception(
                        "SentencePiece initialization failed"
                );
            }

            aedRescorer = new AedRescorer();

            if (!aedRescorer.initialize(aedFile.getAbsolutePath())) {
                throw new Exception(
                        "AED initialization failed: "
                                + aedRescorer.getLastError()
                );
            }

            bufferedSamples = 0;
            initialized = true;
            lastError = "";

            Log.i(TAG, "FP32 recognition model initialized");

            return true;

        } catch (Exception e) {
            lastError = e.getMessage() == null
                    ? e.toString()
                    : e.getMessage();

            Log.e(TAG, "Recognition initialization failed", e);

            release();

            return false;
        }
    }

    private void verifyEncoderModel() throws Exception {

        if (encoderSession == null) {
            throw new Exception("Encoder session is null");
        }

        Map<String, NodeInfo> inputs =
                encoderSession.getInputInfo();

        Map<String, NodeInfo> outputs =
                encoderSession.getOutputInfo();

        if (!inputs.containsKey("mel")) {
            throw new Exception("Encoder input 'mel' not found");
        }

        if (!inputs.containsKey("mel_len")) {
            throw new Exception("Encoder input 'mel_len' not found");
        }

        if (!outputs.containsKey("log_probs")) {
            throw new Exception("Encoder output 'log_probs' not found");
        }

        if (!outputs.containsKey("out_len")) {
            throw new Exception("Encoder output 'out_len' not found");
        }

        if (!outputs.containsKey("enc")) {
            throw new Exception(
                    "Encoder output 'enc' not found; AED requires encoder output"
            );
        }
    }

    public synchronized String acceptAudio(short[] audio, int length) {

        if (!initialized
                || audio == null
                || length <= 0
                || length > audio.length) {
            return null;
        }

        int offset = 0;
        StringBuilder result = new StringBuilder();

        while (offset < length) {

            int remaining = SEGMENT_SAMPLES - bufferedSamples;
            int available = length - offset;

            int copyLength = Math.min(remaining, available);

            System.arraycopy(
                    audio,
                    offset,
                    audioBuffer,
                    bufferedSamples,
                    copyLength
            );

            bufferedSamples += copyLength;
            offset += copyLength;

            if (bufferedSamples >= SEGMENT_SAMPLES) {

                String text = recognizeSegment(
                        audioBuffer,
                        bufferedSamples
                );

                bufferedSamples = 0;

                if (text != null && !text.trim().isEmpty()) {
                    if (result.length() > 0) {
                        result.append(" ");
                    }

                    result.append(text.trim());
                }
            }
        }

        return result.length() == 0
                ? null
                : result.toString();
    }

    private String recognizeSegment(short[] audio, int length) {

        try {
            MelFeatureExtractor.Result melResult =
                    featureExtractor.extract(audio, length);

            if (melResult == null
                    || melResult.data == null
                    || melResult.frames <= 0) {
                return null;
            }

            int frames = melResult.frames;

            if (melResult.data.length != MEL_BINS * frames) {
                throw new Exception(
                        "Invalid mel data size: "
                                + melResult.data.length
                );
            }

            // ONNX input shape: [1, 80, frames]
            float[][][] melInput =
                    new float[1][MEL_BINS][frames];

            for (int m = 0; m < MEL_BINS; m++) {
                System.arraycopy(
                        melResult.data,
                        m * frames,
                        melInput[0][m],
                        0,
                        frames
                );
            }

            long[][] melLength = new long[][]{
                    {frames}
            };

            try (
                    OnnxTensor melTensor =
                            OnnxTensor.createTensor(
                                    environment,
                                    melInput
                            );

                    OnnxTensor lengthTensor =
                            OnnxTensor.createTensor(
                                    environment,
                                    melLength
                            );

                    OrtSession.Result output =
                            encoderSession.run(
                                    Map.of(
                                            "mel", melTensor,
                                            "mel_len", lengthTensor
                                    )
                            )
            ) {

                float[][][] logProbabilities =
                        (float[][][]) output
                                .get("log_probs")
                                .get()
                                .getValue();

                long[] outputLength =
                        (long[]) output
                                .get("out_len")
                                .get()
                                .getValue();

                float[][][] encoderOutput =
                        (float[][][]) output
                                .get("enc")
                                .get()
                                .getValue();

                int timeSteps = (int) outputLength[0];

                if (timeSteps <= 0
                        || logProbabilities.length == 0
                        || timeSteps > logProbabilities[0].length) {
                    return null;
                }

                int vocabularySize =
                        logProbabilities[0][0].length;

                float[] flattened =
                        new float[timeSteps * vocabularySize];

                for (int t = 0; t < timeSteps; t++) {
                    System.arraycopy(
                            logProbabilities[0][t],
                            0,
                            flattened,
                            t * vocabularySize,
                            vocabularySize
                    );
                }

                List<CtcBeamSearch.Candidate> candidates =
                        beamSearch.decode(
                                flattened,
                                timeSteps,
                                vocabularySize
                        );

                if (candidates == null || candidates.isEmpty()) {
                    return null;
                }

                List<int[]> tokenCandidates =
                        new ArrayList<>();

                List<Float> ctcScores =
                        new ArrayList<>();

                for (CtcBeamSearch.Candidate candidate : candidates) {
                    tokenCandidates.add(candidate.tokenIds);
                    ctcScores.add(candidate.score);
                }

                int bestIndex = aedRescorer.rescore(
                        encoderOutput,
                        timeSteps,
                        tokenCandidates,
                        ctcScores
                );

                if (bestIndex < 0
                        || bestIndex >= tokenCandidates.size()) {
                    bestIndex = 0;
                }

                return sentencePieceDecoder.decode(
                        tokenCandidates.get(bestIndex)
                );
            }

        } catch (Exception e) {

            lastError = e.getMessage() == null
                    ? e.toString()
                    : e.getMessage();

            Log.e(TAG, "Recognition segment failed", e);

            return null;
        }
    }

    public synchronized String getLastError() {
        return lastError;
    }

    public synchronized boolean isInitialized() {
        return initialized;
    }

    public synchronized void release() {

        initialized = false;
        bufferedSamples = 0;

        if (aedRescorer != null) {
            try {
                aedRescorer.release();
            } catch (Exception e) {
                Log.e(TAG, "AED release failed", e);
            }
            aedRescorer = null;
        }

        if (sentencePieceDecoder != null) {
            try {
                sentencePieceDecoder.release();
            } catch (Exception e) {
                Log.e(TAG, "SentencePiece release failed", e);
            }
            sentencePieceDecoder = null;
        }

        if (encoderSession != null) {
            try {
                encoderSession.close();
            } catch (Exception e) {
                Log.e(TAG, "Encoder session release failed", e);
            }
            encoderSession = null;
        }

        environment = null;
        featureExtractor = null;
    }
}
