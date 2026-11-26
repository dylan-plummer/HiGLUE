cd scglue;
pip install . --no-dependencies;
cd ..;
# MaxFuse baseline (scgad.integrate_maxfuse; round 8): its dependencies (igraph, leidenalg, scanpy, scikit-learn) are
# already in the higlue environment
python -c "import maxfuse" 2>/dev/null || pip install --no-deps wheels/maxfuse-0.0.2-py3-none-any.whl;
