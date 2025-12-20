import os
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# Import our persistence utility
from gcs_persistence import save_chroma_to_gcs, LOCAL_CHROMA_PATH

# --- Categorized Sources ---
# Specific subpages curated for factual density and age-appropriate vocabulary.
# Domains: Astronomy, Biology, History, Physics, and Earth Science.

SOURCES_BY_AGE = {
    5: [
        # --- Simple Definitions & Nature ---
        "https://simple.wikipedia.org/wiki/Mammal",
        "https://simple.wikipedia.org/wiki/Rain",
        "https://simple.wikipedia.org/wiki/Tree",
        "https://simple.wikipedia.org/wiki/Moon",
        "https://www.ducksters.com/science/biology/animals.php",
        # --- Space & Earth ---
        "https://spaceplace.nasa.gov/menu/solar-system/",
        "https://spaceplace.nasa.gov/blue-sky/en/",
        "https://kids.nationalgeographic.com/space/article/solar-system",
        "https://www.sciencekids.co.nz/sciencefacts/earth.html",
        "https://www.dkfindout.com/us/space/solar-system/",
        # --- Basic History & Society ---
        "https://www.ducksters.com/history/ancient_egypt/pyramids.php",
        "https://www.mrdonn.org/ancienthistory.html",
        "https://www.ducksters.com/biography/world_leaders/george_washington.php",
        "https://simple.wikipedia.org/wiki/Family",
        "https://www.dkfindout.com/us/history/stone-age/",
        # --- Animals & Biology ---
        "https://kids.nationalgeographic.com/animals/mammals/facts/tiger",
        "https://www.worldbookonline.com/kids/article?id=ar830020", # Bird facts
        "https://www.san-diego-zoo-kids.org/animals/panda",
        "https://www.sciencekids.co.nz/sciencefacts/animals/shark.html",
        "https://www.highlightskids.com/science/nature/why-do-leaves-change-color"
    ],
    
    10: [
        # --- Intermediate STEM ---
        "https://climatekids.nasa.gov/greenhouse-effect/",
        "https://www.snexplores.org/article/explainer-what-is-an-atom",
        "https://www.biology4kids.com/files/cell_main.html",
        "https://www.physics4kids.com/files/motion_laws.html",
        "https://www.chem4kids.com/files/elem_pertable.html",
        # --- Concept Explainers ---
        "https://www.wonderopolis.org/wonder/how-does-a-microwave-work",
        "https://www.wonderopolis.org/wonder/what-is-dna",
        "https://simple.wikipedia.org/wiki/Photosynthesis",
        "https://simple.wikipedia.org/wiki/Global_warming",
        "https://www.sciencebuddies.org/science-fair-projects/references/introduction-to-bacteria",
        # --- History & Geography ---
        "https://www.ducksters.com/history/middle_ages_renaissance.php",
        "https://www.ducksters.com/history/civil_rights/african-american_civil_rights_movement.php",
        "https://www.bbc.co.uk/bitesize/topics/z82hsbk/articles/z3c6tfr", # Ancient Greece
        "https://kids.smithsonianmag.com/exploration/how-the-sun-works-180951111/",
        "https://www.historyforkids.net/ancient-rome.html",
        # --- Earth & Environment ---
        "https://www.geography4kids.com/files/earth_tectonics.html",
        "https://www.natgeokids.com/uk/discover/geography/physical-geography/volcano-facts/",
        "https://www.youngzine.org/news/technology/future-transportation-hyperloop",
        "https://www.cbc.ca/kidsnews/post/explainer-what-is-the-metaverse",
        "https://www.mathsisfun.com/geometry/index.html"
    ],
    
    15: [
        # --- Advanced STEM & Physics ---
        "https://en.wikipedia.org/wiki/General_relativity",
        "https://www.scientificamerican.com/article/what-is-quantum-entanglement-and-why-is-it-spooky/",
        "https://www.quantamagazine.org/how-mathematical-curves-power-modern-life-20220209/",
        "https://science.nasa.gov/universe/black-holes/",
        "https://mathworld.wolfram.com/Calculus.html",
        # --- Biology & Medical Science ---
        "https://www.biointeractive.org/classroom-resources/origin-species",
        "https://askabiologist.asu.edu/plosable/genetics-and-obesity",
        "https://www.nature.com/scitable/topicpage/dna-replication-and-causes-of-mutation-409/",
        "https://www.genome.gov/genetics-glossary/CRISPR",
        "https://www.khanacademy.org/science/biology/cellular-molecular-biology",
        # --- World History & Economics ---
        "https://www.history.com/topics/industrial-revolution/industrial-revolution",
        "https://www.britannica.com/event/French-Revolution",
        "https://www.loc.gov/exhibits/magna-carta/legacy-of-the-magna-carta.html",
        "https://www.smithsonianmag.com/history/the-true-story-of-the-reichstag-fire-283164/",
        "https://www.bighistoryproject.com/chapters/1#introduction",
        # --- Contemporary Issues & Theory ---
        "https://www.scientificamerican.com/article/the-neuroscience-of-memory/",
        "https://www.un.org/en/climatechange/what-is-climate-change",
        "https://www.edutopia.org/article/neuroscience-behind-productive-struggle",
        "https://plato.stanford.edu/entries/logic-informal/",
        "https://www.nationalgeographic.com/science/article/human-migration"
    ]
}

def ingest_documents():
    all_chunks = []
    embeddings = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    for age, urls in SOURCES_BY_AGE.items():
        print(f"Processing sources for Age {age}...")
        loader = WebBaseLoader(urls)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(docs)
        
        # 🌟 THE KEY STEP: Add metadata to every chunk
        for chunk in chunks:
            chunk.metadata["target_age"] = age
            
        all_chunks.extend(chunks)

    # Now create the DB with the tagged chunks
    db = Chroma.from_documents(
        all_chunks, 
        embeddings, 
        persist_directory=LOCAL_CHROMA_PATH
    )
    db.persist()
    save_chroma_to_gcs()  

if __name__ == "__main__":
    ingest_documents()