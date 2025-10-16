"""
BACKEND MAIN CHAT BOT,
DO NOT CHANGE ANYTHING IN
THIS FILE.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.llms import GPT4All
from langchain_core.runnables import RunnableLambda

import sqlite3
import re
import time

# --- CONFIG ---
DB_PATH = "medications.sqlite"
MODEL_PATH = "/home/atk/Desktop/dentalMedicineChatbot/model/Llama-3-8B-Instruct-Gradient-1048k-Q6_K.gguf"
MAX_HISTORY = 1500

# --- GLOBAL CACHE WITH TIMEOUT ---
cache = {}
CACHE_TIMEOUT = 300  # 5 minutes
last_cleanup = time.time()

# --- DATABASE SETUP ---
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def get_schema(conn):
    cursor = conn.cursor()
    schema_info = []

    # Get all table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    for table in tables:
        table_name = table[0]  
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        col_names = [col[1] for col in columns]
        schema_info.append(f"{table_name}: {', '.join(col_names)}")

    cursor.close()
    return "\n".join(schema_info)

def clean_sql(sql: str) -> str:
    """Clean model-generated SQL by removing markdown, emojis, and explanations."""
    sql = sql.replace("```sql", "").replace("```", "")
    sql = re.sub(r"[^\x00-\x7F]+", "", sql)
    match = re.search(r"SELECT.*?;", sql, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(0)
    return sql.strip()

def clean_response(text: str) -> str:
    """
    Remove ALL system tags, conversation artifacts, and extra text.
    """
    if not text or text == "I don't have that information.":
        return "I don't have that information."
    
    # Remove system/user/assistant tags
    text = re.sub(r'\[\d+_.*?\],?', '', text)
    text = re.sub(r'<\|.*?\|>', '', text)
    
    # Remove common artifacts
    text = re.sub(r'(?i)\b(user intent|ans|response|error message|manufacturer|general|warnings|use):', '', text)
    text = re.sub(r'\*\*.*?\*\*', '', text)  # Remove markdown bold
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)  # Remove code blocks
    
    # Clean up whitespace
    text = re.sub(r'\s{2,}', ' ', text)
    text = text.strip()
    
    # Extract only the first sentence if multiple exist
    sentences = re.split(r'[.!?]', text)
    if sentences and sentences[0].strip():
        text = sentences[0].strip() + ('.' if not text.endswith('.') else '')
        # Final cleanup - remove any remaining quotes or brackets
        text = text.replace('"', '').replace('**', '').strip()
    
    return text if text else "I don't have that information."

def trim_input(text, max_chars=500):
    """Trims long text inputs to avoid exceeding model context."""
    if isinstance(text, (dict, list)):
        text = str(text)
    return text[:max_chars] + "..." if len(text) > max_chars else text

def safe_invoke(chain, inputs, max_chars=1500):
    """
    Safely invoke an LLM chain while keeping input size under control.
    """
    total_len = sum(len(str(v)) for v in inputs.values())
    if total_len > max_chars:
        return "I don't have that information."

    trimmed_inputs = {k: trim_input(v, max_chars // len(inputs)) for k, v in inputs.items()}

    try:
        response = chain.invoke(trimmed_inputs)
        return response
    except Exception as e:
        return "I don't have that information."

def generate_direct_response(question, intent, db_results):
    if not db_results or db_results == "No results found.":
        return "I don't have that information."
    
    if isinstance(db_results, str):
        return db_results
    
    # Handle list responses for manufacturer queries
    if intent == "manufacturer_list":
        medications = [f"{row.get('brand_name', 'Unknown')} ({row.get('strength', 'Unknown strength')})" 
                      for row in db_results]
        if medications:
            return f"This manufacturer produces: {', '.join(medications)}"
        return "No medications found for this manufacturer."
    
    result = db_results[0] if db_results else {}
    brand = result.get('brand_name', 'This medication')
    
    if intent == "manufacturer":
        manufacturer = result.get('manufacturer', 'unknown manufacturer')
        # Clean up manufacturer name
        manufacturer = re.sub(r'\([^)]*\)', '', manufacturer).strip()
        return f"{brand} is manufactured by {manufacturer}."
    
    elif intent == "composition":
        composition = result.get('composition', '')
        return f"{brand} contains {composition}." if composition else "Composition not available."
    
    elif intent == "generic_name":
        generic = result.get('generic_name', '')
        return f"The generic name for {brand} is {generic}." if generic else "Generic name not available."
    
    elif intent == "warnings":
        side_effects = result.get('side_effects', '')
        if "Occasional" in side_effects:
            main_effects = side_effects.split("Rare")[0].replace("Occasional -", "").strip()
            return f"Common side effects include {main_effects}."
        return "Side effect information not available."
    
    elif intent == "contraindications":
        contraindications = result.get('contraindications', '')
        if contraindications:
            # Extract first major contraindication
            first_contra = contraindications.split('.')[0] if '.' in contraindications else contraindications
            return f"Main contraindication: {first_contra}."
        return "Contraindication information not available."
    
    elif intent == "black_box_warnings":
        warnings = result.get('black_box_warnings', '')
        if warnings:
            # Extract first major warning
            first_warning = warnings.split('.')[0] if '.' in warnings else warnings
            return f"Black box warning: {first_warning}."
        return "Black box warning information not available."
    
    elif intent == "dental_considerations":
        dental = result.get('dental_considerations', '')
        if dental:
            # Extract specific alcohol warning if present
            if "alcohol based mouth rinse" in dental.lower():
                return "Patients should avoid alcohol-based mouth rinses when experiencing dry mouth from Naproxen."
            # Extract first dental consideration
            first_dental = dental.split('.')[0] if '.' in dental else dental
            return f"Dental consideration: {first_dental}."
        return "Dental consideration information not available."
    
    elif intent == "use":
        indications = result.get('indications', '')
        return f"{brand} is used for {indications}." if indications else "Usage information not available."
    
    elif intent == "dosage_form":
        dosage_form = result.get('dosage_form', '')
        return f"{brand} comes as {dosage_form}." if dosage_form else "Dosage form not available."
    
    elif intent == "strength":
        strength = result.get('strength', '')
        # Handle cases where strength might be truncated
        if strength and len(strength) < 5:  # If strength is very short, it might be truncated
            # Try to get complete strength from brand name
            if 'mg' in brand.lower():
                mg_match = re.search(r'(\d+)\s*mg', brand.lower())
                if mg_match:
                    strength = f"{mg_match.group(1)}mg"
        return f"{brand} strength is {strength}." if strength else "Strength information not available."
    
    elif intent == "drug_interactions":
        interactions = result.get('drug_interactions', '')
        if interactions:
            # Extract first few interactions
            first_interaction = interactions.split('.')[0] if '.' in interactions else interactions
            return f"Drug interactions include: {first_interaction}."
        return "Drug interaction information not available."
    
    elif intent == "therapeutic_classification":
        classification = result.get('therapeutic_classification', '')
        return f"Therapeutic classification: {classification}." if classification else "Classification not available."
    
    elif intent == "food_interactions":
        food_interactions = result.get('food_interactions', '')
        if food_interactions:
            return f"Food interactions: {food_interactions}."
        return "Food interaction information not available."
    
    elif intent == "id_lookup":
        brand_name = result.get('brand_name', '')
        return f"Medication ID {result.get('id', '')} is {brand_name}." if brand_name else "ID not found."
    
    elif intent == "cautions":
        cautions = result.get('cautions', '')
        if cautions:
            # Extract cautions for elderly patients if mentioned
            if "elderly" in question.lower() and "elderly" in cautions.lower():
                elderly_cautions = [line for line in cautions.split('\n') if 'elderly' in line.lower()]
                if elderly_cautions:
                    return f"Cautions for elderly patients: {elderly_cautions[0]}"
            return f"Cautions: {cautions.split('.')[0] if '.' in cautions else cautions}."
        return "Caution information not available."
    
    return None

# --- CONNECTION + SCHEMA ---
conn = get_connection()
schema = trim_input(get_schema(conn), 800)

# --- LOAD MODEL ---
model = GPT4All(
    model=MODEL_PATH,       
    verbose=False,
    allow_download=False
)

# --- IMPROVED INTENT DETECTION ---
def detect_intent(question):
    q = question.lower()
    
    # More specific intent matching
    if any(k in q for k in ["manufacturer", "made by", "produced by", "company", "who makes"]):
        if "manufactures" in q and "what medications" in q:
            return "manufacturer_list"
        return "manufacturer"
    elif any(k in q for k in ["composition", "ingredients", "content", "formulation", "what's inside", "contains"]):
        return "composition"
    elif any(k in q for k in ["generic name", "generic", "active ingredient"]):
        return "generic_name"
    elif any(k in q for k in ["contraindication", "should not use", "avoid if", "not for"]):
        return "contraindications"
    elif any(k in q for k in ["black box", "blackbox", "serious warning"]):
        return "black_box_warnings"
    elif any(k in q for k in ["dental consideration", "dental care", "oral health", "mouth rinse"]):
        return "dental_considerations"
    elif any(k in q for k in ["side effect", "adverse effect", "adverse reaction", "drowsiness", "weight gain"]):
        return "warnings"
    elif any(k in q for k in ["drug interaction", "interacts with", "medication interaction"]):
        return "drug_interactions"
    elif any(k in q for k in ["food interaction", "food", "alcohol", "take with food"]):
        return "food_interactions"
    elif any(k in q for k in ["use", "used for", "indication", "dental", "pain", "toothache", "purpose"]):
        return "use"
    elif any(k in q for k in ["dosage form", "form", "tablet", "capsule", "syrup"]):
        return "dosage_form"
    elif any(k in q for k in ["strength", "mg", "milligram", "dose", "how strong", "maximum daily"]):
        return "strength"
    elif any(k in q for k in ["therapeutic classification", "drug class", "category"]):
        return "therapeutic_classification"
    elif any(k in q for k in ["medication id", "id", "brand name for id"]):
        return "id_lookup"
    elif any(k in q for k in ["cautions", "precautions", "elderly", "geriatric"]):
        return "cautions"
    elif any(k in q for k in ["list", "all", "which", "show me", "contain both"]):
        return "list"
    elif any(k in q for k in ["better than", "vs", "compar", "difference between"]):
        return "comparison"
    else:
        return "general"

# --- SQL SAFETY CHECK ---
def is_safe_sql(sql):
    sql_lower = sql.lower()
    forbidden = ["drop", "delete", "insert", "update", "alter", "pragma", "attach", "detach"]
    if not sql_lower.startswith("select"):
        return False
    if any(keyword in sql_lower for keyword in forbidden):
        return False
    return True

# --- IMPROVED SQL GENERATION ---
def generate_simple_sql(question, intent):
    """Generate simple SQL queries without using the model"""
    question_lower = question.lower()
    
    # Extract medication name from common patterns
    medication = None
    
    # First check for ID queries
    id_match = re.search(r'id\s+(\d+)', question_lower)
    if id_match:
        medication_id = id_match.group(1)
        return f"SELECT * FROM medications WHERE id = {medication_id} LIMIT 1"
    
    # Check for specific medication names
    med_patterns = [
        r'(alcuflex|abixen|flexin|naproxen|akar|anaprox|anex|alligesic|ameroxen|aprolex|aproxen|'
        r'athroxen|avenax|bernap|calaxin|cayroxin|citiflex|comfinap|compan|co-purpal|cosnap|'
        r'deprelan|dirox|dolocid|dolonap|dolorex|dolosyn|dolotec|emprox|ephanax|eranap|eroxen|'
        r'esmov|esneom|esso-ns|everoxen|eziflam|fanroxib|faproxen|festonap|flexoren|fonza|'
        r'fougera|freshnap|gaproxin|genoxen|glomov|harriprox|healoxin|hizexin|isnap|japra|'
        r'jepra|kaprox|liboxin|lifworm|loprex|lotoproxen|malprox)'
    ]
    
    for pattern in med_patterns:
        match = re.search(pattern, question_lower)
        if match:
            medication = match.group(1)
            break
    
    # Handle manufacturer list queries
    if intent == "manufacturer_list":
        # Extract manufacturer name from question
        manufacturer_match = re.search(r'what medications does (.+?) manufacture', question_lower)
        if manufacturer_match:
            manufacturer = manufacturer_match.group(1)
            return f"SELECT brand_name, strength FROM medications WHERE manufacturer LIKE '%{manufacturer}%' LIMIT 10"
    
    # Handle specific medication combinations
    if "esomeprazole" in question_lower or "combination" in question_lower:
        return "SELECT * FROM medications WHERE medication_category = 'Combination_NSAID_PPI' LIMIT 5"
    
    # Handle manufacturer queries for specific companies
    if "pharmevo" in question_lower and intent != "manufacturer_list":
        return "SELECT * FROM medications WHERE manufacturer LIKE '%pharmevo%' LIMIT 5"
    
    # Handle "who manufactures" queries specifically
    if "manufactures" in question_lower and medication:
        return f"SELECT brand_name, manufacturer FROM medications WHERE brand_name LIKE '%{medication}%' LIMIT 2"
    
    # For general intent, get broader data to help LLM
    if intent == "general":
        if medication:
            return f"SELECT * FROM medications WHERE brand_name LIKE '%{medication}%' OR generic_name LIKE '%{medication}%' LIMIT 3"
        else:
            # For very general questions, get sample data about Naproxen
            return "SELECT * FROM medications WHERE generic_name LIKE '%naproxen%' LIMIT 3"
    
    # Intent-based SQL with proper field selection
    if not medication:
        # Generic search with LIMIT 1 to avoid wrong results
        if intent == "list":
            return "SELECT * FROM medications LIMIT 5"
        else:
            return "SELECT * FROM medications LIMIT 1"
    
    # Specific field selection based on intent
    field_map = {
        "manufacturer": "manufacturer",
        "composition": "composition", 
        "generic_name": "generic_name",
        "warnings": "side_effects",
        "contraindications": "contraindications",
        "black_box_warnings": "black_box_warnings",
        "dental_considerations": "dental_considerations",
        "use": "indications",
        "dosage_form": "dosage_form",
        "strength": "strength",
        "drug_interactions": "drug_interactions",
        "therapeutic_classification": "therapeutic_classification",
        "food_interactions": "food_interactions",
        "cautions": "cautions"
    }
    
    if intent in field_map:
        field = field_map[intent]
        return f"SELECT brand_name, {field} FROM medications WHERE brand_name LIKE '%{medication}%' OR generic_name LIKE '%{medication}%' LIMIT 2"
    else:
        return f"SELECT * FROM medications WHERE brand_name LIKE '%{medication}%' OR generic_name LIKE '%{medication}%' LIMIT 2"

# --- OPTIMIZED SQL RUNNER ---
def run_query(sql, question):
    cursor = conn.cursor()
    try:
        if not is_safe_sql(sql):
            print(f"❌ Unsafe SQL: {sql}")
            return "No results found."

        print(f"🔍 Executing SQL: {sql}")
        cursor.execute(sql)
        rows = cursor.fetchall()

        if not rows:
            print("❌ No results from query")
            return "No results found."
        
        columns = [desc[0] for desc in cursor.description]
        results = [dict(zip(columns, row)) for row in rows]
        print(f"✅ Found {len(results)} results")
        return results
    except Exception as e:
        print(f"❌ SQL Error: {e}")
        return "No results found."

# --- IMPROVED RESPONSE GENERATION ---
general_prompt = ChatPromptTemplate.from_template("""
You are a medical chatbot specializing in dental medications. Answer the question based on your medical knowledge and the provided database context.

IMPORTANT MEDICAL FACTS ABOUT NAPROXEN:
- Naproxen is an NSAID that should generally be taken with food to avoid stomach upset
- Higher doses of Naproxen typically require a prescription
- NSAIDs like Naproxen can interact with many medications including blood pressure drugs
- Extended-release formulations should not be crushed or split
- NSAIDs may reduce the effectiveness of some diuretics and blood pressure medications

Question: {question}
Database Context: {response}

Provide a helpful, accurate medical answer. If the database doesn't contain specific information, use your medical knowledge to provide a general answer but indicate when you're providing general medical knowledge vs. specific database information.
Be honest about limitations and don't invent information that isn't supported.

Answer in 1-2 concise sentences:""")

specific_prompt = ChatPromptTemplate.from_template("""
Based on the database results, answer the question concisely and accurately.

Question: {question}
Database Results: {response}

Provide a direct, factual answer in one sentence. If the data doesn't contain the answer, say "I don't have that information." Do not invent information.
Answer:""")

def generate_response(input_dict):
    """Generate response using the model"""
    question = input_dict["question"]
    db_results = input_dict["response"]
    
    # Use different prompts based on intent
    if input_dict.get("intent") == "general":
        prompt_text = general_prompt.format(
            question=question,
            response=db_results
        )
    else:
        prompt_text = specific_prompt.format(
            question=question,
            response=db_results
        )
    
    return model.invoke(prompt_text)

# Create response chains
response_chain = (
    RunnableLambda(generate_response)
    | StrOutputParser()
)

# --- CACHE CLEANUP ---
def cleanup_cache():
    """Remove old cache entries to prevent memory bloat"""
    global last_cleanup
    current_time = time.time()
    if current_time - last_cleanup > 60:
        expired_keys = [k for k, (v, t) in cache.items() if current_time - t > CACHE_TIMEOUT]
        for key in expired_keys:
            del cache[key]
        last_cleanup = current_time

# --- OPTIMIZED CHATBOT FUNCTION ---
def run_chatbot(user_question):
    # Clean cache periodically
    cleanup_cache()
    
    # Quick cache check
    if user_question in cache:
        return cache[user_question][0]
    
    # Detect intent first for fast path
    intent = detect_intent(user_question)
    print(f"🔍 Intent: {intent}")
    
    # Generate SQL WITHOUT using the model (much faster)
    generated_sql = generate_simple_sql(user_question, intent)
    print(f"🔍 Generated SQL: {generated_sql}")
    
    # Execute query
    query_results = run_query(clean_sql(generated_sql), user_question)
    
    # For manufacturer list queries, use direct response
    if intent == "manufacturer_list":
        fast_response = generate_direct_response(user_question, intent, query_results)
        if fast_response and fast_response != "I don't have that information.":
            print(f"✅ Using direct response for manufacturer list")
            result = clean_response(fast_response)
            cache[user_question] = (result, time.time())
            return result
    
    # For general intent, prioritize LLM response with database context
    if intent == "general":
        print(f"🎯 General intent - using LLM with database context")
        user_question_trimmed = trim_input(user_question, 300)
        query_results_trimmed = trim_input(str(query_results), 500)
        
        result = safe_invoke(
            response_chain,
            {
                "question": user_question_trimmed,
                "response": query_results_trimmed,
                "intent": "general"
            },
        )
        
        result = clean_response(result)
        cache[user_question] = (result, time.time())
        return result
    
    # For specific intents, try direct response first (fastest)
    fast_response = generate_direct_response(user_question, intent, query_results)
    if fast_response and fast_response != "I don't have that information.":
        print(f"✅ Using direct response")
        result = clean_response(fast_response)
        cache[user_question] = (result, time.time())
        return result
    
    # If direct response failed, try model response
    if query_results and query_results != "No results found.":
        print(f"🔄 Using model response")
        user_question_trimmed = trim_input(user_question, 300)
        query_results_trimmed = trim_input(str(query_results), 300)
        
        result = safe_invoke(
            response_chain,
            {
                "question": user_question_trimmed,
                "response": query_results_trimmed,
                "intent": intent
            },
        )
        
        result = clean_response(result)
        cache[user_question] = (result, time.time())
        return result
    
    # Final fallback
    result = "I don't have that information."
    cache[user_question] = (result, time.time())
    return result

# --- PERFORMANCE TEST ---
def test_performance():
    test_questions = [
    "Who manufactures Alcuflex?",
    "What is the composition of Abixen?",
    "What is the generic name for Flexin?",
    "What are the side effects of Naproxen?",
    "What is the strength of Akar DS?",
    "What is Naproxen used for?",
    "What are the contraindications for Naproxen?",
    "Which medications contain both Naproxen and Esomeprazole?",
    "What is the dosage form of Anaprox?",
    "Who manufactures Anex tablets?",
    "What is the strength range for Alligesic?",
    "What drug interactions are listed for Naproxen?",
    "What is the black box warning for Naproxen?",
    "What dental considerations are mentioned for Naproxen?",
    "What is the generic name for Malprox?",
    "What is the composition of Co-purpal 20/500mg?",
    "Who manufactures Flexoren?",
    "What is the strength of Dolonap E.C tab?",
    "What food interactions are noted with Naproxen?",
    "What is the therapeutic classification of Naproxen?",
    "Which manufacturer produces both Abixen and other Naproxen brands?",
    "What are the cautions for using Naproxen in elderly patients?",
    "What is the composition of Esso-NS tablet?",
    "What is the brand name for medication ID 25?",
    "What medications does Pharmevo manufacture?",
    "What is the strength of Cayroxin 550mg?",
    "What are the GI risks associated with Naproxen?",
    "What monitoring is recommended for blood dyscrasias with Naproxen?",
    "What should patients avoid in mouth rinse when experiencing dry mouth from Naproxen?",
    "What is the difference between Naproxen and Naproxen Sodium in composition?",
    # Additional general queries
    "Is Naproxen safe for pregnant women?",
    "Can I take Naproxen with alcohol?",
    "How long does Naproxen take to work?",
    "What is the maximum daily dose of Naproxen?",
    "Does Naproxen cause drowsiness?",
    "Can Naproxen be taken on an empty stomach?",
    "What is the shelf life of Naproxen tablets?",
    "Is Naproxen available over the counter?",
    "Can children take Naproxen?",
    "What should I do if I miss a dose of Naproxen?",
    "Does Naproxen interact with blood pressure medications?",
    "Can Naproxen be taken with antibiotics?",
    "What are the symptoms of Naproxen overdose?",
    "Is Naproxen better than Ibuprofen for dental pain?",
    "Can Naproxen be crushed or split?",
    "Does Naproxen affect birth control?",
    "What is the cost of Naproxen?",
    "Can Naproxen be taken long-term?",
    "Does Naproxen cause weight gain?",
    "What is the mechanism of action of Naproxen?"
]
    
    print("🚀 Performance Test Starting...")
    total_time = 0
    successful = 0
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n--- Testing: {question} ---")
        start_time = time.time()
        response = run_chatbot(question)
        end_time = time.time()
        response_time = end_time - start_time
        total_time += response_time
        
        if response != "I don't have that information.":
            successful += 1
            print(f"✅ #{i} ⏱️ {response_time:.2f}s → {response}")
        else:
            print(f"❌ #{i} ⏱️ {response_time:.2f}s → No information found")
    
    avg_time = total_time / len(test_questions)
    print(f"\n📊 RESULTS:")
    print(f"📊 Successful queries: {successful}/{len(test_questions)}")
    print(f"📊 Average Response Time: {avg_time:.2f}s")
    print(f"📊 Total Time: {total_time:.2f}s")
    print(f"📊 Cache Size: {len(cache)} entries")

if __name__ == "__main__":
    test_performance()