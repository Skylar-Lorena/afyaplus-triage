"""Functional tools for the AfyaPlus agent."""
from langchain_core.tools import tool


@tool
def calculate_medication_volume(
    dose_mg: float,
    concentration_mg_per_ml: float
) -> str:
    """Calculate medication volume in mL from prescribed dose and concentration.
    
    Use this tool when the user asks for dosage calculations, medication
    volume conversions, or infusion preparation math.
    
    Args:
        dose_mg: Prescribed dose in milligrams. Must be positive.
        concentration_mg_per_ml: Medication concentration in mg/mL.
            Must be positive and non-zero.
    
    Returns:
        Volume in mL formatted to 2 decimal places, or an error message
        if inputs are invalid.
    """
    try:
        if dose_mg <= 0:
            return "Error: dose_mg must be a positive number."
        if concentration_mg_per_ml <= 0:
            return "Error: concentration_mg_per_ml must be positive."
        
        volume = dose_mg / concentration_mg_per_ml
        return f"{volume:.2f} mL"
    
    except ZeroDivisionError:
        return "Error: concentration cannot be zero."
    except Exception as e:
        return f"Calculation error ({type(e).__name__}): {e}"