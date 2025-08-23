from pathlib import Path
import cv2
import numpy as np

def analyze_gear(ideal_path: Path, sample_path: Path, tip_thickness: int = 10, min_area: int = 30):
    # ---- read & preprocess ----
    ideal = cv2.imread(str(ideal_path), cv2.IMREAD_GRAYSCALE)
    sample = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
    if ideal is None or sample is None:
        raise FileNotFoundError("Image not found")

    # resize sample to match ideal
    if sample.shape != ideal.shape:
        sample = cv2.resize(sample, (ideal.shape[1], ideal.shape[0]), interpolation=cv2.INTER_NEAREST)

    # binarize both
    def binarize(img):
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(b) > 127:
            b = cv2.bitwise_not(b)
        return b

    ideal_bin = binarize(ideal)
    sample_bin = binarize(sample)

    # ---- find tips mask ----
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(ideal_bin, kernel, iterations=tip_thickness)
    tips_mask = cv2.subtract(ideal_bin, eroded)

    # ---- count contours ----
    def count(mask):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in cnts if cv2.contourArea(c) >= min_area]

    total_teeth = len(count(tips_mask))

    missing = cv2.bitwise_and(tips_mask, cv2.bitwise_not(sample_bin))
    broken_cnts = count(missing)
    broken = len(broken_cnts)

    # ---- classification ----
    ratio = broken / max(total_teeth, 1)
    if broken == 0:
        state = "normal"
    elif ratio >= 0.6:
        state = "worn out"
    else:
        state = "damaged (some teeth broken)"

    # ---- save visuals ----
    vis = cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis, broken_cnts, -1, (0, 0, 255), 2)
    out_dir = sample_path.parent / "out"
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / f"annotated_{sample_path.name}"), vis)
    cv2.imwrite(str(out_dir / f"missing_{sample_path.name}"), missing)

    return {
        "file": sample_path.name,
        "total_teeth": total_teeth,
        "broken_or_worn_teeth": broken,
        "ratio": round(ratio, 3),
        "classification": state
    }

if __name__ == "__main__":
    folder = Path(__file__).parent
    ideal = folder / "ideal.jpg"
    samples = [folder / f"sample{i}.jpg" for i in range(2, 7) if (folder / f"sample{i}.jpg").exists()]

    if not ideal.exists():
        raise SystemExit("ideal.jpg not found")
    if not samples:
        raise SystemExit("No sample images found")

    print("Gear Inspection Results")
    print("-" * 32)
    for s in samples:
        res = analyze_gear(ideal, s)
        print(f"{res['file']:>12}: {res['classification']:<28}  "
              f"broken/worn={res['broken_or_worn_teeth']:>2}/{res['total_teeth']}  "
              f"({res['ratio']*100:.1f}%)")
    print("\nAnnotated images saved in the 'out' folder.")
