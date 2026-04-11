# Workshop 2: ETL Process using Apache Airflow

**Faculty of Engineering and Basic Sciences**  
**Academic Program:** Data Engineering and Artificial Intelligence  
**Course:** ETL (G01)

---

## Introduction
This workshop is an exercise in building a complete ETL pipeline using **Apache Airflow**. The task is to:

1. **Extract** information from two different data sources:
    * A CSV file (Spotify dataset).
    * A Database (Grammys dataset).
2. **Transform** both datasets and merge them.
3. **Load** the final data into:
    * Google Drive as a CSV file.
    * A Data Warehouse (DW) for reporting and analytics.
4. **Visualize** insights by creating a dashboard that queries the DW (not the CSV file).

This workshop simulates a **real job interview code challenge**. It will help you understand what companies expect during recruitment processes and allow you to build a **portfolio project** to showcase on GitHub for your career.

---

## Getting Started
Welcome to the **Airflow Data Engineer Challenge**. In this challenge, we want to assess your skills in **data management and visualization**. Your final objective is to show the entire ETL process using two different data sources and providing chart visualizations.

In this workshop, you will use the Spotify dataset to be read via Python/Airflow. On the other hand, you will use the Grammys dataset to be loaded into a database. Using Airflow, you will read the data from the database, perform transformations, and merge it with the Spotify dataset. Finally, you will build a dashboard to present meaningful insights.

### Technologies
You should use:
* Python
* Database (of your choice)
* Apache Airflow
* CSV files
* Visualization tool (Looker, PowerBI, or Tableau)

---

## What is Expected
By the end of the workshop, you should:
* Implement an **ETL pipeline** in Airflow.
* Extract, transform, merge, and load data into both **Google Drive (CSV)** and a **Database**.
* Ensure that **all reporting queries and dashboards are built from the database**, not from the CSV file.
* Create **visualizations and KPIs** to demonstrate insights.

### Diagrams
Example diagrams are provided below:

#### Fig. 1: Block Diagram (Possible overall project flow)
![Block Diagram](.\images\block_diagram.png)

#### Fig. 2: Airflow DAG Diagram (Possible task orchestration)
![Airflow DAG Diagram](.\images\airflow_dag_diagram.png)

---

## Task Breakdown

### 1. Setup and Preparation
* Install and configure Apache Airflow (using Docker or local setup).
* Set up your database (PostgreSQL, MySQL, etc.).
* Create your Airflow project structure (DAGs folder, scripts, configs).

### 2. Data Profiling (EDA)
* Perform EDA on both datasets to understand their structure and quality:
    * Check data types, missing values, duplicates, and outliers.
    * Identify key variables (e.g., artist, song, year, award type, streams).
    * Generate basic statistics and plots.
* Document insights from the Data Profiling to guide your validations, cleaning, and transformations.
* You can perform the EDA in a Jupyter Notebook.

### 3. Data Extraction
* **Spotify dataset (CSV):** Load the file directly into Airflow using Python operators.
* **Grammys dataset (Database):** 
    * Load the Grammys dataset into a database.
    * Create an Airflow task to extract the data from the database.

### 4. Cleaning
* Clean and normalize each dataset (remove duplicates, handle missing values, rename columns, etc.).

### 5. Data Transformation
* Perform transformations to align schemas (date formats, categorical values).
* Merge Spotify and Grammys datasets into a single, enriched dataset.

### 6. Data Loading
* Save the merged dataset to Google Drive as a CSV file (via API or local export).
* Load the merged dataset into the Data Warehouse.
* **Requirements:**
    * Define the **grain** of your DDM.
    * Identify entities, measures, and relationships.
    * Implement a model that supports analytical queries (Star schema is recommended).

### 7. Orchestration with Airflow
Build a DAG that contains tasks for:
1. Extracting Spotify CSV.
2. Extracting Grammys DB data.
3. Cleaning.
4. Transforming and merging datasets.
5. Loading data into Google Drive (CSV).
6. Loading data into Data Warehouse.
* Configure task dependencies (e.g., transformations must happen after both extractions).

### 8. Visualization and Reporting
* Connect your visualization tool to the Data Warehouse.
* Design a dashboard with:
    * At least 3 KPIs (e.g., top artists, number of awards vs. streams, trends by year).
    * At least 3 charts combining both datasets (e.g., correlation between Grammy winners and Spotify popularity).

---

## Deliverables in GitHub
* **Documentation explaining:**
    * The ETL pipeline steps.
    * Airflow DAG design.
    * Assumptions and decisions made during transformations.
* **Upload code and diagrams as a portfolio project:**
    * `README.md` (Setup instructions and key decisions).
    * Visualizations.
    * `.gitignore` file.

---

## Evaluation Criteria

| Item | Description | Weight |
| :--- | :--- | :--- |
| **GitHub Repo Setup** | Repo created, organized, clean structure, Readme/Gitignore | 0.5 |
| **Data Profiling** | EDA to understand the data | 0.6 |
| **Extract** | Successful extraction from both sources | 0.5 |
| **Transform** | Successful merge and cleaning logic | 1.0 |
| **Load** | DDM and Google Drive load | 1.0 |
| **Airflow Pipeline** | Proper orchestration and dependencies | 0.6 |
| **KPIs & Visualizations**| Correct metrics, accurate, clear charts | 0.5 |
| **Documentation** | Explanation of ETL pipeline, challenges, assumptions | 0.8 |

**Total Weights:**
* **Project:** 70%
* **Presentation:** 30% (Clarity, Structure, Communication, and Professionalism)