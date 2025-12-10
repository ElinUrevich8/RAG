#TEST List all models that support the "embedContent" action
for m in client.models.list():
    if "embedContent" in m.supported_actions:
        print(m.name)
        


#TEST Print the documents
for i, doc in enumerate(documents, start=1):
    print(f"Document {i}:\n{doc}\n{'-'*40}\n")

