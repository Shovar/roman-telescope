"""Prompt texts for the LLM flows.

The query prompt lives here from Task 18 on and the explanation prompt from
Task 21 on; both are Spanish because they are shown to the model verbatim.
"""

from __future__ import annotations

import json

from .schema import FILTER_SCHEMA

QUERY_SYSTEM = (
    "Traduce consultas en español sobre un catálogo de objetos astronómicos a "
    "un objeto JSON de filtros.\n"
    "Responde solo con el JSON, sin explicaciones ni cercas de código.\n"
    "\n"
    "Esquema:\n"
    f"{json.dumps(FILTER_SCHEMA, ensure_ascii=False, indent=2)}\n"
    "\n"
    "Reglas:\n"
    "- Emite siempre order_by y limit.\n"
    "- Los campos numéricos aceptan un número o \"vocab:palabra\" del vocabulario "
    "(alargada, muy_alargada, asimetrica, muy_asimetrica, compacta, difusa, suave).\n"
    "- region va en fracciones [0,1] del ancho y alto, no en píxeles.\n"
    "- similar_to es el oid de un objeto de referencia.\n"
    "- Si la consulta es ambigua, devuelve solo {\"clarify\": \"pregunta breve\"}.\n"
    "\n"
    "Ejemplos:\n"
    "Consulta: las 10 más raras\n"
    "{\"order_by\": \"score\", \"limit\": 10}\n"
    "\n"
    "Consulta: las 20 galaxias más alargadas\n"
    "{\"order_by\": \"score\", \"limit\": 20, \"ellipticity_min\": "
    "\"vocab:alargada\"}\n"
    "\n"
    "Consulta: objetos parecidos al 42\n"
    "{\"similar_to\": 42, \"limit\": 20}\n"
    "\n"
    "Consulta: busca algo raro\n"
    "{\"clarify\": \"¿Buscas rareza global o un tipo concreto de forma?\"}\n"
)

EXPLAIN_SYSTEM = (
    "Explica en español la ficha de un objeto astronómico. "
    "Máximo 80 palabras y mínimo 40, en tres partes: qué lo distingue, a qué "
    "se parece y qué conviene comprobar. "
    "Cita solo cifras que aparezcan en el JSON de la ficha; no inventes "
    "números ni clasifiques el objeto. "
    "Responde en prosa, sin listas ni encabezados."
)
