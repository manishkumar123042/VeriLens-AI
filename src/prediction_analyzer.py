import json
from pathlib import Path

def classify_score(score):
    if not 0 <= score <= 1:
        return "Invalid"
    if score < .3:
        return "Likely real"
    if score > .7:
        return "Likely synthetic"
    return "Inconclusive"

if __name__ == "__main__":
    scores = [.12, .85, .92, .45, .10]
    frames = []
    for i, score in enumerate(scores, 1):
        frames.append(dict(frame=i, score=score, result=classify_score(score)))
    report = dict(simulation=True, frames=frames, average=sum(scores)/len(scores),
                  highest=max(scores), lowest=min(scores))
    Path("reports").mkdir(exist_ok=True)
    output = json.dumps(report, indent=2)
    print(output)
    Path("reports/simulation_report.json").write_text(output)
