# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.
    """
    history = []
    optimizer = Adam(get_parameters(model), lr=lr)

    n = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        # Training mode
        Tensor.training = True

        # Shuffle training data
        indices = Tensor.randperm(n)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0.0
        num_batches = 0

        # Mini-batch training
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            optimizer.zero_grad()

            predictions = model(X_batch)
            loss = predictions.sparse_categorical_crossentropy(y_batch)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        train_loss = epoch_loss / num_batches

        # Validation mode
        Tensor.training = False

        val_predictions = model(X_val)
        val_loss = val_predictions.sparse_categorical_crossentropy(y_val).item()

        # Classification accuracy
        predicted_classes = val_predictions.argmax(axis=1)
        val_accuracy = (predicted_classes == y_val).mean().item()

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy
        })

    # Restore training mode
    Tensor.training = True

    return history