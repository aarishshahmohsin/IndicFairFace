import sys
import pandas as pd
from typing import List, Dict
from SPARQLWrapper import SPARQLWrapper, JSON
from string import Template
import os


class WikiDataQueryResults:
    """
    A class that can be used to query data from Wikidata using SPARQL and return the results as a Pandas DataFrame or a list
    of values for a specific key.
    """

    def __init__(self, query: str):
        """
        Initializes the WikiDataQueryResults object with a SPARQL query string.
        :param query: A SPARQL query string.
        """
        self.user_agent = "WDQS-example Python/%s.%s" % (
            sys.version_info[0],
            sys.version_info[1],
        )
        self.endpoint_url = "https://query.wikidata.org/sparql"
        self.sparql = SPARQLWrapper(self.endpoint_url, agent=self.user_agent)
        self.sparql.setQuery(query)
        self.sparql.setReturnFormat(JSON)

    def __transform2dicts(self, results: List[Dict]) -> List[Dict]:
        """
        Helper function to transform SPARQL query results into a list of dictionaries.
        :param results: A list of query results returned by SPARQLWrapper.
        :return: A list of dictionaries, where each dictionary represents a result row and has keys corresponding to the
        variables in the SPARQL SELECT clause.
        """
        new_results = []
        for result in results:
            new_result = {}
            for key in result:
                new_result[key] = result[key]["value"]
            new_results.append(new_result)
        return new_results

    def _load(self) -> List[Dict]:
        """
        Helper function that loads the data from Wikidata using the SPARQLWrapper library, and transforms the results into
        a list of dictionaries.
        :return: A list of dictionaries, where each dictionary represents a result row and has keys corresponding to the
        variables in the SPARQL SELECT clause.
        """
        results = self.sparql.queryAndConvert()["results"]["bindings"]
        results = self.__transform2dicts(results)
        return results

    def load_as_dataframe(self) -> pd.DataFrame:
        """
        Executes the SPARQL query and returns the results as a Pandas DataFrame.
        :return: A Pandas DataFrame representing the query results.
        """
        results = self._load()
        return pd.DataFrame.from_dict(results)


indian_states_qcodes = {
    # States
    "Andhra Pradesh": "Q1159",
    "Arunachal Pradesh": "Q1162",
    "Assam": "Q1164",
    "Bihar": "Q1165",
    "Chhattisgarh": "Q1168",
    "Goa": "Q1171",
    "Gujarat": "Q1061",
    "Haryana": "Q1174",
    "Himachal Pradesh": "Q1177",
    "Jharkhand": "Q1184",
    "Karnataka": "Q1185",
    "Kerala": "Q1186",
    "Madhya Pradesh": "Q1188",
    "Maharashtra": "Q1191",
    "Manipur": "Q1193",
    "Meghalaya": "Q1195",
    "Mizoram": "Q1502",
    "Nagaland": "Q1599",
    "Odisha": "Q22048",
    "Punjab": "Q22424",
    "Rajasthan": "Q1437",
    "Sikkim": "Q1505",
    "Tamil Nadu": "Q1445",
    "Telangana": "Q677037",
    "Tripura": "Q1363",
    "Uttar Pradesh": "Q1498",
    "Uttarakhand": "Q1499",
    "West Bengal": "Q1356",
    # Union Territories
    "Andaman and Nicobar Islands": "Q40888",
    "Chandigarh": "Q43433",
    "Dadra and Nagar Haveli and Daman and Diu": "Q77997266",
    "Delhi": "Q1353",
    "Jammu and Kashmir": "Q66278313",
    "Ladakh": "Q200667",
    "Lakshadweep": "Q26927",
    "Puducherry": "Q66743",
}


def get_template(state, gender):
    gender_codes = {"male": "Q6581097", "female": "Q6581072"}
    query = """
SELECT DISTINCT ?person ?personLabel ?image ?birthDate ?association ?associationLabel WHERE {
  ?person wdt:P31 wd:Q5;                # instance of human
          wdt:P21 wd:$gender_id;           # gender 
#           wdt:P27 wd:Q668;             # citizen of India
          wdt:P18 ?image.              # has image

  # Association with the state (Uttar Pradesh or subregions)
  {
    ?person wdt:P19|wdt:P551|wdt:P937 ?association.  # birthplace OR residence OR work location
    ?association wdt:P131* wd:$state_id.             # within state or its subregions
  }
  UNION
  {
    ?person wdt:P69 ?association.                    # educated at institution in state
    ?association wdt:P131* wd:$state_id.
  }
  UNION
  {
    ?person wdt:P39 ?position.                       # held position
    ?position wdt:P768 ?association.                 # constituency
    ?association wdt:P131* wd:$state_id.
  }

  OPTIONAL { ?person wdt:P569 ?birthDate. } # birth date

  SERVICE wikibase:label {
    bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en".
  }
}
"""
    template = Template(query)
    query = template.substitute(state_id=state, gender_id=gender_codes[gender])
    return query


def get_df(state_name, state_id, save=False):
    query_male = get_template(state_id, "male")
    data_extract_male = WikiDataQueryResults(query=query_male)
    query_female = get_template(state_id, "female")
    data_extract_female = WikiDataQueryResults(query=query_female)

    df_male = data_extract_male.load_as_dataframe()
    df_male["Gender"] = "male"
    df_female = data_extract_female.load_as_dataframe()
    df_female["Gender"] = "female"
    df = pd.concat([df_male, df_female], ignore_index=False)

    if save:
        df.to_csv(f"./data/{state_name}.csv", index=False)
    print(state_name, df.shape[0])
    return df


os.makedirs("./data", exist_ok=True)


def download():
    for state_name, state_id in indian_states_qcodes.items():
        if os.path.exists(f"./data/{state_name}.csv"):
            continue
        try:
            print(f"Exracting for {state_name}")
            df = get_df(state_name, state_id, True)
            print(f"Success for {state_name}")
        except Exception as e:
            print(f"Failure for {state_name}")
            print(f"Error: {e}")


def get_counts():
    state_rows = []
    for file_name in os.listdir("./data"):
        if file_name.endswith("csv"):
            print(f"filename", file_name)
            try:
                df = pd.read_csv("./data/" + file_name)
                state_rows.append(
                    (
                        file_name,
                        df.shape[0],
                        len(df[df["Gender"] == "male"]),
                        len(df[df["Gender"] == "female"]),
                    )
                )
            except:
                state_rows.append((file_name, 0, 0, 0))

    print("Total counts: ", len(state_rows))
    state_rows_df = pd.DataFrame(
        state_rows, columns=["State", "Count", "Count_male", "Count_female"]
    )
    state_rows_df.to_csv("./counts.csv", index=False)


if __name__ == "__main__":
    download()
    get_counts()
