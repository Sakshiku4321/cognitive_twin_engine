# GitHub Copilot Coding Session – Cognitive Twin Engine

## 1. Project Overview

**Project Name:** Cognitive Twin Engine  
**AI Coding Assistant:** GitHub Copilot  
**IDE:** Visual Studio Code  
**Programming Language:** Python  
**Backend:** FastAPI / Uvicorn  
**Core Concept:** Generative AI and Monte Carlo Simulation

The Cognitive Twin Engine is an AI-based decision simulation system designed to model human decision-making patterns and explore possible outcomes in different situations.

During development, I used GitHub Copilot as a coding assistant to understand the codebase, identify errors, debug backend issues, and improve the implementation.

## 2. The Problem I Faced

While testing the backend, I encountered a JSON serialization error.

The backend was generating prediction results using NumPy operations. However, some returned values were NumPy data types rather than standard Python data types.

These NumPy values were not directly compatible with the JSON serialization process, which caused problems when the API tried to return prediction results.

I needed to identify the source of the issue and make the backend responses JSON-compatible.

## 3. How I Used GitHub Copilot

I used GitHub Copilot Chat inside VS Code to investigate and fix the issue.

### Step 1: Understanding the Codebase

I asked Copilot to inspect the following files:

- `src/engine.py`
- `src/models.py`
- `src/app.py`

Copilot read the engine implementation in multiple sections to understand how prediction results were generated and passed to the API.

This helped examine the relationship between the prediction engine, data models, and backend response handling.

### Step 2: Identifying the Root Cause

After inspecting the files, Copilot identified the main issue:

The backend was returning NumPy types that could not be serialized directly into JSON.

This helped narrow down the problem instead of randomly changing different parts of the application.

### Step 3: Fixing the API Response

Copilot modified `src/app.py` to add explicit `float()` conversions for numeric values before returning API responses.

This ensured that numeric outputs were converted into standard Python floating-point values.

### Step 4: Fixing the Prediction Engine

Copilot also modified `src/engine.py` to ensure that:

- Probability values were returned as Python floats.
- Confidence values used standard Python float types.
- Utility values were converted properly.
- The prediction method returned JSON-compatible numeric values.
- Summary output handled numeric values correctly.

These changes helped maintain consistent data types throughout the prediction and response pipeline.

## 4. Summary of Changes

| File | Changes |
|---|---|
| `src/app.py` | Added explicit float conversions before returning API responses. |
| `src/engine.py` | Converted NumPy numeric values into standard Python floats. |
| `src/engine.py` | Updated prediction output handling. |
| `src/engine.py` | Ensured summary output used proper numeric types. |

## 5. Testing Instructions Suggested by Copilot

After making the changes, Copilot suggested restarting the backend and testing the application.

The suggested steps were:

1. Stop the running server using `Ctrl + C`.
2. Restart the backend using:

```powershell
c:/python313/python.exe -m uvicorn src.app:app --reload
```

3. Open the application at:

```text
http://127.0.0.1:8000
```

4. Click the **Load Sample Profile** button.
5. Click the **Run Prediction** button.
6. Check whether the prediction executes without the previous JSON serialization error.

These were the testing instructions provided by Copilot.

## 6. What I Learned

This debugging experience helped me understand several practical engineering concepts:

- How JSON serialization works in backend applications.
- Why NumPy data types may require conversion before being returned through an API.
- How to trace errors across multiple Python files.
- How prediction engines communicate with backend APIs.
- How to use AI coding assistants for debugging and code improvement.
- Why reviewing and testing AI-generated code is important.

## 7. My Experience with GitHub Copilot

I used GitHub Copilot as a development partner rather than simply asking it to generate code.

The most useful part was its ability to inspect multiple files, understand the flow of the application, identify the root cause, and suggest changes across different components.

This experience showed me how AI coding assistants can make debugging more systematic and help developers solve real-world engineering problems.

**Key Takeaway:** I learned that effective AI-assisted development is not just about generating code. It is about understanding the problem, validating the suggested solution, and testing the application to ensure that the changes work correctly.