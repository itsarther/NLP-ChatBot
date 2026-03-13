from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
import os

try:
    data = pd.read_csv("conv.csv", encoding="utf-8", engine="python")
    data["question"] = data["question"].fillna("")
except Exception as e:
    data = pd.DataFrame(columns=["question", "answer"])

app = Flask(__name__)

@app.route("/", methods=["POST", "GET"])
def home():
    chat_history = []
    
    if request.method == "POST":
        history_json = request.form.get("history", "[]")
        try:
            chat_history = json.loads(history_json)
        except json.JSONDecodeError:
            chat_history = []
            
        qts = request.form.get("qts", "").strip()
        
        if qts:
            msg = "Sorry, I couldn't understand that."
            qts_lower = qts.lower()
            
            if len(data) > 0:
                texts = [qts_lower] + data["question"].str.lower().tolist()
                
                cv = TfidfVectorizer(stop_words="english")
                try:
                    vector = cv.fit_transform(texts)
                    cs = cosine_similarity(vector)
                    scores = cs[0][1:]
                    
                    data["score"] = scores * 100
                    result = data.sort_values(by="score", ascending=False)
                    result = result[result["score"] > 15]
                    
                    if len(result) == 0:
                        if "thank" in qts_lower:
                            msg = "Thank you! Visit again 😊"
                    else:
                        msg = str(result.iloc[0]["answer"])
                except Exception:
                    pass
            else:
                if "thank" in qts_lower:
                    msg = "Thank you! Visit again 😊"

            chat_history.append({"sender": "user", "text": qts})
            chat_history.append({"sender": "bot", "text": msg})

        return render_template("home.html", chat_history=chat_history, history_json=json.dumps(chat_history))

    return render_template("home.html", chat_history=[], history_json="[]")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))