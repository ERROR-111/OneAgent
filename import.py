import os
# Set the API key as an environment variable
os.environ["SERPER_API_KEY"] = "d0ca813b05f69b3f99b1557bfd7ca33fd39285ab"
from langchain_community.utilities import GoogleSerperAPIWrapper
# Initialize the wrapper
search = GoogleSerperAPIWrapper()
# Perform a search query
result = search.run("What is the capital of France?")
print(result)