#!/bin/bash
pkill -f arc_cognitive_loop.py
nohup python3 -u /root/arc_agi_3/arc_cognitive_loop.py > /root/arc_agi_3/communication/loop_orchestrator.log 2>&1 &
echo 'Metatron ARC Cognitive Loop Orchestrator iniciado em segundo plano com sucesso (Modo Unbuffered)!'
