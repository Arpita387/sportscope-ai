# SPORTSCOPE AI – Dataset Documentation

> **IMPORTANT NOTICE:** The included `demo_fitness_data.csv` file contains **SYNTHETIC DEMO DATA** created solely for demonstration and technical evaluation of **SPORTSCOPE AI (SIH26067)**. It does **not** represent official government records, Khelo India measurements, or actual historical state-level sports selections.

## Expected Input CSV Schema

| Column Name | Required / Optional | Type | Description |
|---|---|---|---|
| `State` | Required | String | Indian State or Union Territory name |
| `District` | Required | String | District name |
| `Total_Participants` | Recommended | Integer | Total youth assessed in the district |
| `Male_Participants` | Optional | Integer | Male participants assessed |
| `Female_Participants` | Optional | Integer | Female participants assessed |
| `Average_Age` | Optional | Float | Mean age of assessed participants (years) |
| `Average_Height` | Optional | Float | Mean height (cm) |
| `Average_Weight` | Optional | Float | Mean weight (kg) |
| `BMI_Average` | Optional | Float | Mean Body Mass Index (kg/m²) |
| `Speed_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized sprint/speed performance score |
| `Endurance_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized aerobic endurance score |
| `Strength_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized muscular strength score |
| `Flexibility_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized flexibility score |
| `Agility_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized shuttle/agility score |
| `Balance_Test_Score` | Fitness (Recommended) | Float (0–100) | Normalized static/dynamic balance score |
| `Historical_Selections` | Validation (Optional) | Integer | Historical state-level sports selections |
| `Selection_Rate` | Validation (Optional) | Float (%) | `(Historical_Selections / Total_Participants) * 100` |

## Replacing Demo Data with Real Data

1. Open **Data Management** in the SPORTSCOPE AI sidebar.
2. Download the CSV template or review the schema above.
3. Upload your district-level aggregated CSV dataset.
4. Review missing values, duplicates, and preprocessing choices before running K-Means clustering.

## Potential Real-World Data Sources (For Production Deployment)

- **Khelo India Fitness Assessment Program** (school & community fitness batteries)
- **Sports Authority of India (SAI)** National Centre of Excellence & Talent Identification records
- **State Sports Directorates & District Sports Offices** annual selection trial logs
- **National School Games (SGFI)** district-level participation & qualification registries
