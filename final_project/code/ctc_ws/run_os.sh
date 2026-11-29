until grep -aq V4B_DONE /work/v4b.log; do sleep 10; done
/work/work/venv/bin/python ctcws_verifier.py eval --work /work/work --out /work/os --configs configs_oracle_sweep.json && echo OS_DONE
