import ollama

# basic example of chat with thinking and ability to append messages to its history
response = ollama.chat(
  model='qwen3.5:2b',
  messages=[{'role': 'user', 'content': 'How many letter r are in strawberry?'}],
  think=True,
  stream=False,
)
print(response.message.thinking, response.message.content)

# embedding example
response1 = ollama.embed(model="nomic-embed-text", input="What is the capital of France?")
print(response1.embeddings[0])

# model creation example
ollama.create(model='david', from_="llama3.2", parameters={"temperature": 1.3}, system="You are David, a very intelligent assistant who answers questions concisely and informatively.")

# model one time request example
response2 = ollama.generate(model='david', prompt="What is the meaning of life?", stream=False)
print(response2['response'])
