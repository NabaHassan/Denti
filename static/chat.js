document.getElementById("send-btn").addEventListener("click", sendMessage);
document.getElementById("user-input").addEventListener("keypress", function (e) {
  if (e.key === "Enter") sendMessage();
});

async function sendMessage() {
  const input = document.getElementById("user-input");
  const message = input.value.trim();
  if (!message) return;

  const chatBox = document.getElementById("chat-box");

  // Add user message
  const userMsg = document.createElement("div");
  userMsg.classList.add("user-message");
  userMsg.textContent = message;
  chatBox.appendChild(userMsg);

  // Scroll down
  chatBox.scrollTop = chatBox.scrollHeight;

  input.value = "";

  // Add typing indicator
  const botTyping = document.createElement("div");
  botTyping.classList.add("bot-message");
  botTyping.textContent = "Denti is thinking...";
  chatBox.appendChild(botTyping);

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    const data = await response.json();

    botTyping.textContent = data.reply;
  } catch (error) {
    botTyping.textContent = "⚠️ Sorry, something went wrong. Please try again.";
  }

  chatBox.scrollTop = chatBox.scrollHeight;
}
