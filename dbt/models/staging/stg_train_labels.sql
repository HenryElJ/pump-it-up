select id, status_group
from {{ source('raw', 'train_labels') }}
