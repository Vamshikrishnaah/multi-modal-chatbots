import spacy

nlp = spacy.load("en_core_web_sm")

def extract_intent_entities(text: str):
    doc = nlp(text)

    entities = {
        "COLOR": [],
        "SIZE": [],
        "PRODUCT": []
    }

    for token in doc:
        if token.text.lower() in ["small", "medium", "large"]:
            entities["SIZE"].append(token.text)

    for ent in doc.ents:
        if ent.label_ in ["PRODUCT", "ORG", "NORP"]:
            entities["PRODUCT"].append(ent.text)

    intent = "product_search"
    if "recommend" in text.lower():
        intent = "recommendation"

    return intent, entities
