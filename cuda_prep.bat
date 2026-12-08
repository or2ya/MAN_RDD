@echo off
setlocal

:: Settings
set "CUDA_INDEX=https://download.pytorch.org/whl/cu130"

:: Check Python
python --version
if errorlevel 1 (
    echo Python failed to respond.
    exit /b 1
)

:: Reinstall PyTorch
choice /c YN /n /m "Reinstall PyTorch CUDA? (y/n): "

if errorlevel 2 (
    echo Skipping PyTorch reinstallation.
) else (
    python -m pip uninstall torch -y
    if errorlevel 1 exit /b 1

    python -m pip install torch --index-url "%CUDA_INDEX%" --no-cache-dir
    if errorlevel 1 (
        echo PyTorch installation failed.
        exit /b 1
    )
)

:: Reinstall Torchvision
choice /c YN /n /m "Reinstall Torchvision CUDA? (y/n): "

if errorlevel 2 (
    echo Skipping Torchvision reinstallation.
) else (
    python -m pip uninstall torchvision -y
    if errorlevel 1 exit /b 1

    python -m pip install torchvision --index-url "%CUDA_INDEX%" --no-cache-dir
    if errorlevel 1 (
        echo Torchvision installation failed.
        exit /b 1
    )
)

:: Check dependencies
python -m pip check
if errorlevel 1 exit /b 1

:: Check CUDA and NMS
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available()); print('NMS:', torchvision.ops.nms(torch.tensor([[0.,0.,10.,10.]], device='cuda'), torch.tensor([0.9], device='cuda'), 0.5))"

if errorlevel 1 (
    echo CUDA or NMS verification failed.
    exit /b 1
)

echo Successfully finished preparation.
exit /b 0