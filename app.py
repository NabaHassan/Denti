from flask import Flask, render_template, request, jsonify
from chatbot_backend import run_chatbot  # Make sure this file exists in the same folder

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def home():
    # Flask automatically looks inside the "templates" folder, so no need to use "./static/templates/"
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_input = data.get("message", "")
    if not user_input.strip():
        return jsonify({"reply": "Please enter a question."})

    # Run your chatbot
    response = run_chatbot(user_input)
    return jsonify({"reply": response})


if __name__ == "__main__":
    app.run(debug=True, port=8000)
