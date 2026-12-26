{{- define "cascadegate.name" -}}
{{- .Chart.Name -}}
{{- end -}}
{{- define "cascadegate.fullname" -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- define "cascadegate.labels" -}}
app.kubernetes.io/name: {{ include "cascadegate.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}
{{- define "cascadegate.selectorLabels" -}}
app.kubernetes.io/name: {{ include "cascadegate.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
