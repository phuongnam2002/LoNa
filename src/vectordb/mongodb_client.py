from typing import List, Dict, Any, Optional
from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger(__name__)


class MongoDBClient:
    def __init__(self, uri: str, database_name: str, collection_prefix: str = "chunks"):
        self.uri = uri
        self.database_name = database_name
        self.collection_prefix = collection_prefix

        self.client = AsyncIOMotorClient(uri)
        self.db = self.client[database_name]

        logger.info(
            f"MongoDB client initialized for database '{database_name}' with collection prefix '{collection_prefix}'")

    def get_collection(self, namespace: str = "default"):
        collection_name = f"{self.collection_prefix}_{namespace}"
        return self.db[collection_name]

    async def ensure_text_index(self, namespace: str = "default"):
        collection = self.get_collection(namespace)
        try:
            indexes = await collection.list_indexes().to_list(None)

            has_text_index = False
            for idx in indexes:
                keys = idx.get("key", {})
                for value in keys.items():
                    if value == "text":
                        has_text_index = True
                        logger.info(f"Text index already exists: '{idx['name']}' in {namespace}")
                        return

            if not has_text_index:
                logger.info(f"Creating text index on text fields in {namespace}...")
                await collection.create_index(
                    [
                        ("original_text_content", "text"),
                        ("contextualized_text_content", "text")
                    ],
                    name="text_search_index",
                    default_language="none"
                )
                logger.info(f"✓ Text index created successfully in {namespace}")

        except Exception as e:
            logger.error(f"Error ensuring text index: {e}")
            raise

    async def verify_connection(self):
        try:
            # Ping database
            await self.client.admin.command("ping")
            logger.info("MongoDB connection verified")

            indexes = await self.collection.list_indexes().to_list(None)
            index_names = [idx["name"] for idx in indexes]

            has_text_index = False
            text_index_name = None
            text_index_field = None
            for idx in indexes:
                keys = idx.get("key", {})
                for key, value in keys.items():
                    if value == "text":
                        has_text_index = True
                        text_index_name = idx["name"]
                        text_index_field = key
                        break

            if not has_text_index:
                logger.warning(
                    "No text index found. Full-text search may not work properly."
                )
                logger.info(f"Available indexes: {index_names}")
            else:
                logger.info(f"Text index found: '{text_index_name}' on field '{text_index_field}'")

        except Exception as e:
            logger.error(f"Error verifying MongoDB connection: {e}")
            raise

    async def text_search(
            self,
            query: str,
            top_k: Optional[int] = None,
            doc_ids: Optional[List[str]] = None,
            namespace: str = "default"
    ) -> tuple[List[Dict[str, Any]], List[float]]:
        try:
            if top_k is None:
                from config.settings import get_settings
                settings = get_settings()
                top_k = settings.default_fulltext_search_top_k

            find_filter = {"$text": {"$search": query}}

            if doc_ids is not None:
                find_filter = {"$and": [{"_id": {"$in": doc_ids}}, find_filter]}

            projection = {"score": {"$meta": "textScore"}}

            collection = self.get_collection(namespace)

            cursor = (
                collection.find(find_filter, projection)
                .sort([("score", {"$meta": "textScore"})])
                .limit(top_k)
            )

            docs = await cursor.to_list(length=top_k)

            documents = []
            scores = []

            for doc in docs:
                score = doc.pop("score", 0.0)
                scores.append(score)

                if "_id" in doc:
                    doc["id"] = str(doc["_id"])
                    del doc["_id"]

                documents.append(doc)

            logger.info(
                f"Full-text search returned {len(documents)} results for query: '{query[:50]}...'"
            )

            return documents, scores

        except Exception as e:
            logger.error(f"Error during full-text search: {e}", exc_info=True)
            return [], []

    async def bulk_insert(self, documents: List[Dict[str, Any]], namespace: str = "default") -> int:
        collection = self.get_collection(namespace)
        try:
            if not documents:
                return 0

            result = await collection.insert_many(documents, ordered=False)
            count = len(result.inserted_ids)
            logger.info(f"Inserted {count} documents into MongoDB ({namespace})")
            return count

        except Exception as e:
            if hasattr(e, 'details') and 'writeErrors' in e.details:
                inserted_count = e.details.get('nInserted', 0)
                write_errors = e.details.get('writeErrors', [])

                duplicate_errors = [err for err in write_errors if err.get('code') == 11000]
                other_errors = [err for err in write_errors if err.get('code') != 11000]

                if duplicate_errors:
                    logger.warning(f"Skipped {len(duplicate_errors)} duplicate documents in {namespace}")

                if other_errors:
                    logger.error(
                        f"Bulk insert had {len(other_errors)} non-duplicate errors in {namespace}: {other_errors[:3]}")

                if inserted_count > 0:
                    logger.info(
                        f"Successfully inserted {inserted_count} documents in {namespace} despite {len(write_errors)} errors")
                    return inserted_count
                else:
                    logger.error(f"Bulk insert failed completely in {namespace}: {e}")
                    raise
            else:
                logger.error(f"Bulk insert error in {namespace}: {e}", exc_info=True)
                raise

    async def get_chunks_by_ids(self, chunk_ids: List[str], namespace: str = "default") -> List[Dict[str, Any]]:
        try:
            if not chunk_ids:
                return []

            collection = self.get_collection(namespace)

            cursor = collection.find({"_id": {"$in": chunk_ids}})
            chunks = await cursor.to_list(length=len(chunk_ids))

            for chunk in chunks:
                if "_id" in chunk:
                    chunk["id"] = str(chunk["_id"])
                    del chunk["_id"]

            logger.info(f"Fetched {len(chunks)} chunks from MongoDB")
            return chunks

        except Exception as e:
            logger.error(f"Get chunks by IDs error: {e}")
            raise

    async def delete_by_id(self, chunk_id: str, namespace: str = "default") -> int:
        try:
            collection = self.get_collection(namespace)
            result = await collection.delete_one({"_id": chunk_id})
            logger.info(f"Deleted {result.deleted_count} chunk(s) with ID {chunk_id} from MongoDB ({namespace})")
            return result.deleted_count
        except Exception as e:
            logger.error(f"Error deleting chunk {chunk_id} from MongoDB ({namespace}): {e}")
            raise

    async def clear_collection(self, namespace: str = "default") -> None:
        collection = self.get_collection(namespace)
        collection_name = f"{self.collection_prefix}_{namespace}"
        try:
            # Get count before clearing
            count = await collection.count_documents({})

            if count == 0:
                logger.info(f"Collection {collection_name} is already empty")
                return

            result = await collection.delete_many({})

            logger.info(f"Cleared {result.deleted_count} documents from MongoDB collection {collection_name}")

        except Exception as e:
            logger.error(f"Error clearing MongoDB collection {collection_name}: {e}")
            raise
