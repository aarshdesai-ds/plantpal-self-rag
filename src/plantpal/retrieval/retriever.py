from dotenv import load_dotenv
from plantpal.vectordb.vector_store import load_store
from plantpal.utils.config import config

load_dotenv()

store = load_store()
retriever = store.as_retriever(search_kwargs = {"k": config["retrieval"]["k"]})
