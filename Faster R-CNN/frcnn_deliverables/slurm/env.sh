# Great Lakes settings for the ROB 535 course account (Ed post on the course allocation).
# Limits: 1 GPU per job, 2 concurrent jobs, 8 h per job, $60.91 per student.
# gpu_mig40 bills $0.00274/min (about $0.16/h), so a 16 h fine-tune is about $2.60.
export GL_ACCOUNT="rob535_navarch565_f26_class"
export COURSE="/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class"
export SHARED="${COURSE}/shared_data"
export WORK="${COURSE}/${USER}/rob535_frcnn"
export REPO="${HOME}/weather-adaptive-point-pillars"     # where you cloned the team repo

export IMAGES="${WORK}/images100k"   # link to a folder holding train/ and val/
export DATA="${WORK}/data"           # output of prepare_bdd100k.py
export RUN="${RUN:-${WORK}/runs/frcnn_bdd100k}"   # each run sets its own
export VENV="${WORK}/venv"
export SCRIPTS="${REPO}/Faster R-CNN/frcnn_deliverables/scripts"
export DELIV="${REPO}/Faster R-CNN/frcnn_deliverables"
