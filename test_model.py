import numpy as np
from model import train_and_predict, get_accuracy

def test_predictions_not_none():
    """
    Test 1: Sprawdza, czy otrzymujemy jakąkolwiek predykcję.
    """
    preds, _ = train_and_predict()
    assert preds is not None, "Predictions should not be None."

def test_predictions_length():
    """
    Test 2: Sprawdza, czy długość listy predykcji jest większa od 0
    i czy odpowiada przewidywanej liczbie próbek testowych.
    """
    preds, y_test = train_and_predict()
    assert len(preds) > 0, "Lista predykcji nie powinna być pusta."
    assert len(preds) == len(y_test), "Liczba predykcji musi odpowiadać liczbie etykiet testowych."

def test_predictions_value_range():
    """
    Test 3: Sprawdza, czy wartości w predykcjach mieszczą się w spodziewanym zakresie.
    Dla zbioru Iris mamy 3 klasy (0, 1, 2).
    """
    preds, _ = train_and_predict()
    # Konwersja do unikalnych wartości i sprawdzenie czy zawierają się w zbiorze {0, 1, 2}
    unique_preds = set(preds)
    valid_classes = {0, 1, 2}
    assert unique_preds.issubset(valid_classes), f"Znaleziono nieprawidlowe klasy w predykcji: {unique_preds}"

def test_model_accuracy():
    """
    Test 4: Sprawdza, czy model osiąga co najmniej 70% dokładności.
    """
    preds, y_test = train_and_predict()
    accuracy = get_accuracy(preds, y_test)
    assert accuracy >= 0.70, f"Dokladnosc modelu jest zbyt niska: {accuracy*100:.2f}% (wymagane min. 70%)"