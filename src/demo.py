import torch
from pathlib import Path
from data import OfficeHomeDataset
from models import CacheModel

class Demo:
    def __init__(self, order: list, seed: int, frac: float, num_samples: int) -> None:
        """order is the domain order, frac is the part of each segment used in the stream
        and num_samples is the number of sample predictions that are shown"""
        self.order = order
        self.seed = seed
        self.frac = frac
        self.num_samples = num_samples

        self.cwd = Path.cwd()
        self.output_dir = Path(self.cwd, "outputs/demo")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.dataset = OfficeHomeDataset(seed=seed)
        self.stream, self.segments = self.dataset.create_stream(order, frac=frac)

        # the features are extracted once with frozen clip, every other run reuses them
        if not Path(self.cwd, "data/features_vitb16.pt").exists():
            CacheModel().extract_features(self.dataset)

    def run(self, eviction: str | None, slots: int | None) -> list:
        """it runs one method over the stream (predict first, then update the cache) and returns the predictions.
        eviction None means zero-shot, so the cache is never updated"""
        model = CacheModel(eviction=eviction or "entropy", slots=slots, seed=self.seed)
        preds = []
        for step, idx in enumerate(self.stream):
            preds.append(model.predict([idx]).item())
            if eviction is not None:
                model.update(idx, step)

        return preds

    def report(self, results: dict) -> str:
        """it makes a text report with the online accuracy of every method and some sample predictions"""
        labels = [self.dataset[idx]["label"] for idx in self.stream]
        classnames = self.dataset.classnames
        lines = [f"Stream: order {''.join(d[0] for d in self.order)}, seed {self.seed}, frac {self.frac}, {len(self.stream)} images", ""]

        lines.append("Online accuracy (%)")
        for name, preds in results.items():
            acc = sum(p == y for p, y in zip(preds, labels)) / len(labels) * 100
            lines.append(f"  {name:<10}{acc:6.2f}")

        lines += ["", "Sample predictions (input image -> true class | " + " | ".join(results) + ")"]
        # the samples are taken from the end of the stream, where the cache is already full
        for idx, pos in [(self.stream[i], i) for i in range(len(self.stream) - self.num_samples, len(self.stream))]:
            item = self.dataset[idx]
            image = Path(item["image_path"]).relative_to(self.dataset.data_path)
            preds = " | ".join(classnames[results[name][pos]] for name in results)
            lines.append(f"  {image} -> {classnames[item['label']]} | {preds}")

        return "\n".join(lines)

def main(order: list, seed: int, frac: float, num_samples: int) -> None:
    demo = Demo(order=order, seed=seed, frac=frac, num_samples=num_samples)
    runs = {"zero_shot": (None, None), "entropy": ("entropy", 3), "cmr": ("cmr", 3)}
    results = {name: demo.run(eviction, slots) for name, (eviction, slots) in runs.items()}

    text = demo.report(results)
    print(text)
    out_path = Path(demo.output_dir, "demo_output.txt")
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"\nDemo output saved at {out_path}")

if __name__ == "__main__":
    main(["Art", "Clipart", "Product", "Real World"], seed=0, frac=0.1, num_samples=10)
