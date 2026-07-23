from src.main_pipeline import run_pipeline


def predict():

    result = run_pipeline(save_outputs=True)

    if result is None:
        print("Feature extraction failed")
        return

    print("\n===== ANALYSIS REPORT =====\n")

    print("Audio Length       :", result["audio_length"])
    print("Video Length       :", result["video_length"])

    print("\n--- AUDIO ---")
    print("Mean               :", round(result["audio_mean"], 5))
    print("Std Dev            :", round(result["audio_std"], 5))

    print("\n--- VIDEO ---")
    print("Mean               :", round(result["video_mean"], 5))
    print("Std Dev            :", round(result["video_std"], 5))

    print("\n--- SYNCHRONIZATION ---")
    print("Max Correlation    :", round(result["max_correlation"], 5))
    print("Best Lag           :", result["best_lag"])

    print("\nLag vs Correlation (sample):")
    for lag, corr in result["lag_analysis"]:
        print(f" Lag {lag:>3} → {round(corr,5)}")

    

    print("\n(Note: Final decision is analytical, not classification)")


if __name__ == "__main__":
    predict()