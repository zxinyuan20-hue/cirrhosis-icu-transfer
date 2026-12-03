"""Check source accessibility before extraction; use read-only, zero-row queries."""
from database import connect

TABLES = {
    "mimiciv": {"mimiciv_hosp": "admissions diagnoses_icd labevents procedures_icd transfers",
                "mimiciv_icu": "chartevents icustays inputevents procedureevents",
                "mimiciv_derived": "icustay_detail first_day_sofa", "mimiciv_note": "radiology"},
    "eicu": {"eicu": "patient diagnosis pasthistory lab careplangeneral careplaneol pivoted_vital treatment apachepatientresult apacheapsvar infusiondrug respiratorycare respiratorycharting"}
}


def check():
    for db, schemas in TABLES.items():
        with connect(db, options="-c default_transaction_read_only=on") as connection, connection.cursor() as cursor:
            for schema, tables in schemas.items():
                for table in tables.split():
                    cursor.execute(f"SELECT 1 FROM {schema}.{table} LIMIT 0")
            if db == "eicu":
                cursor.execute("SELECT patientunitstayid, chartoffset, entryoffset, heartrate, respiratoryrate, spo2, ibp_mean, nibp_mean FROM eicu.pivoted_vital LIMIT 0")
        print(f"{db}: required source relations accessible.")


if __name__ == "__main__":
    check()

