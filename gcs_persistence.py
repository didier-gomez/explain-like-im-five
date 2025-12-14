import os
import zipfile
import shutil
from google.cloud import storage
from google.cloud.exceptions import NotFound

GCS_BUCKET_NAME = "explain-rag-vector-db-ddgenai" 
LOCAL_CHROMA_PATH = "/tmp/chroma_index"
GCS_ZIP_NAME = "chroma_index.zip"

def load_chroma_from_gcs():
    """Downloads the Chroma DB zip file from GCS and extracts it locally."""
    download_path = None
    
    # 1. Ensure the local directory exists before attempting to write/extract
    os.makedirs(LOCAL_CHROMA_PATH, exist_ok=True)

    print(f"Attempting to load Chroma DB index from GCS: gs://{GCS_BUCKET_NAME}/{GCS_ZIP_NAME}")

    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(GCS_BUCKET_NAME)
        blob = bucket.blob(GCS_ZIP_NAME)
        
        # Check if the blob exists (important for the very first run)
        if not blob.exists():
            print("Warning: GCS vector index not found. Chroma DB will start empty on first run.")
            return

        # 2. Download the zip file to a temporary location
        # Assignment now happens here, but the variable exists in the function scope
        download_path = os.path.join("/tmp", "download_" + GCS_ZIP_NAME) 
        blob.download_to_filename(download_path)
        
        # 3. Extract the contents into the parent of the target path (/tmp)
        with zipfile.ZipFile(download_path, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(LOCAL_CHROMA_PATH)) 
        
        print(f"Successfully extracted Chroma DB to {LOCAL_CHROMA_PATH}.")
        
    except NotFound:
        print("GCS Object not found (Expected on first run). Continuing with empty Chroma DB.")
    except Exception as e:
        print(f"GCS Load FAILED: {e}")
    finally:
        # Clean up the temporary downloaded zip file if it exists
        if download_path and os.path.exists(download_path): 
            os.remove(download_path)
            print(f"Cleaned up temporary file: {download_path}")