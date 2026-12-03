"""PostgreSQL access using standard libpq authentication and read-only sessions."""
import os

import psycopg2


def connect(database, *, options):
    variable = {"mimiciv": "CIRRHOSIS_MIMIC_DB", "eicu": "CIRRHOSIS_EICU_DB"}[database]
    return psycopg2.connect(dbname=os.environ.get(variable, database), options=options)

