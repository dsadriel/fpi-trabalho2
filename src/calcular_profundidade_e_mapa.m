function [profundidadeM, mapaCinza] = calcular_profundidade_e_mapa(dispMap, fx, baseline, zMin, zMax)
% CALCULAR_PROFUNDIDADE_E_MAPA Converte disparidade (px) em profundidade métrica (m)
% e gera o mapa de profundidades em tons de cinza conforme especificação do enunciado:
% "pixels mais profundos são mais claros neste mapa".
%
% Entradas:
%   dispMap  - Mapa de disparidade em pixels
%   fx       - Distância focal retificada (já ajustada pela escala da imagem)
%   baseline - Distância entre as câmeras em metros
%   zMin     - Profundidade mínima para mapeamento em tons de cinza (m), ex.: 3
%   zMax     - Profundidade máxima para mapeamento em tons de cinza (m), ex.: 50
%
% Saídas:
%   profundidadeM - Matriz de profundidade Z em metros (single)
%   mapaCinza     - Imagem uint8 [0..255] onde mais profundo = mais claro

    if nargin < 4 || isempty(zMin)
        zMin = 3.0;
    end
    if nargin < 5 || isempty(zMax)
        zMax = 50.0;
    end

    % Evita divisão por zero em disparidades muito pequenas (regiões muito distantes / céu)
    dMin = (fx * baseline) / zMax;
    dispSegura = max(single(dispMap), single(dMin));

    % Z = (f * B) / d
    profundidadeM = (single(fx) * single(baseline)) ./ dispSegura;

    % Saturação no intervalo [zMin, zMax] para boa visualização do contraste
    zClip = min(max(profundidadeM, single(zMin)), single(zMax));

    % Normalização linear: zMin -> 0 (preto/perto), zMax -> 255 (branco/longe)
    normZ = (zClip - single(zMin)) / single(zMax - zMin);
    mapaCinza = uint8(round(normZ * 255));
end
